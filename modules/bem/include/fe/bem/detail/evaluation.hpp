#pragma once
/// \file
/// The evaluation of potentials at points, without a matrix. The terms on one interface form a layer, whose cells,
/// rules and distinct kernels are shared. The densities (A u)(y) times the weights are computed once at the points of
/// the rules of every cell; a point then costs one evaluation of each kernel per point of the rules, and a product with
/// the densities.
/// - The cells more than `near` diameters away: the rules of degree `degree`, in runs of consecutive cells.
/// - The cells closer than that: the rules of degree `near_degree`, down to half a diameter.
/// - The closer cells: the polar rules of singular/rules.hpp around the closest point of the cell. x - y is the plain
///   difference, since no point is evaluated closer than 1e-4 of a cell.
/// - A point on the interface, or next to it: the closer cells are evaluated at three points near it, at a distance
///   where a hypersingular kernel keeps its digits, and extrapolated. The potentials are smooth there up to the
///   surface, whatever the kernel. On the interface, the three points are inside the medium of each term.
///
/// With the FFM, a fast sum replaces the first item for the kernels that it knows: it runs over all the cells at the
/// rules of degree `degree`, and the part of the near and close cells is then taken away again for each point. The FFM
/// computes the pairs of neighbouring points exactly, so this loses nothing but rounding errors.

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "fe/bem/detail/assembly_impl.hpp"
#include "fe/bem/detail/cell_geometry.hpp"
#include "fe/bem/detail/cell_tree.hpp"
#include "fe/bem/detail/ffm.hpp"
#include "fe/bem/detail/terms.hpp"
#include "fe/bem/potential.hpp"
#include "fe/linalg/detail/threads.hpp"
#include "fe/reference/quadrature.hpp"
#include "fe/space/cell_values.hpp"

namespace fe::detail {

/// Throws std::invalid_argument for the options that no evaluation takes, naming `where`.
inline void check_options(const EvaluationOptions& options, const std::string& where) {
  worker_count(options.threads, where.c_str());
  if (options.method != Evaluation::ffm) return;
  if (!ffm_available())
    invalid_argument(where + ": the framework was built without the Fast Free Memory method (configure it with "
                             "FE_USE_FFM=ON and the folder of openffm in FE_FFM_DIR)");
  if (!(options.tolerance > 0 && options.tolerance < 1))
    invalid_argument(where + ": the tolerance is " + std::to_string(options.tolerance));
}

/// The point of a surface (or line) closest to a point on it or next to it.
template <int SpaceDim>
struct Foot {
  Eigen::Matrix<double, SpaceDim, 1> point, normal;  ///< the normal is the mean one where several cells meet
  double distance = 0;                               ///< of the point to its foot; 0 for a point on the surface
  double size = 0;                                   ///< the diameter of the largest cell of the foot
};

/// The points closer than this times the size of a cell are next to the surface.
template <class T>
constexpr double foot_step = std::is_same_v<T, float> ? 1e-3 : 1e-4;

/// A cell close to a point, and its closest point.
struct CloseCell {
  Index cell;
  singular::Projection foot;
};

/// The cells closer to x than `reach` times their size, among the cells whose balls are.
template <class T, int Dim, int SpaceDim>
std::vector<CloseCell> close_cells(const Mesh<T, Dim, SpaceDim>& mesh, const std::vector<CellDistance<T>>& balls,
                                   const CellTree<T, SpaceDim>& tree, const Eigen::Matrix<T, SpaceDim, 1>& x,
                                   double reach) {
  std::vector<CloseCell> close;
  for (const CellDistance<T>& c : balls) {
    const double radius = reach * double(tree.balls().diameter(c.cell));
    if (double(c.distance) >= radius) continue;
    singular::Projection foot = singular::closest_point(cell_view(mesh, c.cell), x.template cast<double>());
    if (foot.dist < radius) close.push_back({c.cell, std::move(foot)});
  }
  return close;
}

/// The foot of x among its close cells, if x is closer than foot_step. A point on the mesh, up to contact_tolerance or
/// the rounding of x, is at the distance 0.
template <class T, int Dim, int SpaceDim>
std::optional<Foot<SpaceDim>> find_foot(const Mesh<T, Dim, SpaceDim>& mesh, const CellTree<T, SpaceDim>& tree,
                                        const Eigen::Matrix<T, SpaceDim, 1>& x, const std::vector<CloseCell>& close) {
  const Vector<T>& diameter = tree.balls().diameter;
  const auto closest = std::min_element(
      close.begin(), close.end(), [](const CloseCell& a, const CloseCell& b) { return a.foot.dist < b.foot.dist; });
  if (closest == close.end()) return std::nullopt;
  Foot<SpaceDim> foot;
  foot.size = double(diameter(closest->cell));
  foot.distance = closest->foot.dist;
  const double tolerance =
      std::max(double(contact_tolerance<T>()) * foot.size,
               8 * double(std::numeric_limits<T>::epsilon()) * (double(x.cwiseAbs().maxCoeff()) + foot.size));
  if (foot.distance > std::max(tolerance, foot_step<T> * foot.size)) return std::nullopt;
  foot.point = cell_view(mesh, closest->cell).y_at(closest->foot.u.transpose()).row(0).transpose();
  foot.normal.setZero();
  for (const CloseCell& c : close) {
    if (c.foot.dist > foot.distance + tolerance) continue;  // not a cell of this foot
    const PointMatrix<T, Dim> xi = c.foot.u.template cast<T>();
    foot.normal += mesh.normals(c.cell, xi).second.col(0).template cast<double>();
    foot.size = std::max(foot.size, double(diameter(c.cell)));
  }
  foot.normal.normalize();
  if (foot.distance <= tolerance) foot.distance = 0;
  return foot;
}

template <class Scalar, class Model>
class PotentialEvaluator {
  using T = typename Model::Real;
  static constexpr int SpaceDim = Model::space_dim;
  static constexpr int Dim = SpaceDim - 1;
  using Point = Eigen::Matrix<T, SpaceDim, 1>;
  using Values = CellValues<T, Dim, SpaceDim>;
  using Term = BemTerm<Scalar, T, SpaceDim>;

 public:
  /// Options that check_options accepts.
  PotentialEvaluator(const Potential<Scalar, Model>& potential, const EvaluationOptions& options);
  /// values += the potentials of the coefficients X at the points.
  void run(PointsIn<T, SpaceDim> points, Eigen::Ref<const Matrix<Scalar>> X, MatrixOut<Scalar> values);

 private:
  /// A density (A u)(y): an operator on a field.
  struct Density {
    int field;
    Operator op;
    int components;  ///< copies x the components of the operator
  };
  /// A distinct kernel on an interface, for one orientation of the normals, and the densities that it multiplies.
  struct LayerKernel {
    struct Part {
      int density;
      const std::vector<ProductEntry>* entries;
      Scalar factor;
    };
    const Term* term;
    std::vector<Part> parts;
    /// With the FFM, the sums of a kernel that it knows: one, or one per component of a gradient.
    std::vector<std::unique_ptr<FastSum>> sums;
    bool fast() const noexcept { return !sums.empty(); }
  };
  /// Points of the interface with their weighted densities: those of cell c are the columns offset[c], ...,
  /// offset[c + 1] - 1. densities[k] is points x (components x right sides).
  struct Sources {
    std::vector<Index> offset;
    PointMatrix<T, SpaceDim> points, normals;
    std::vector<Matrix<Scalar>> densities;
  };
  struct Layer {
    const Mesh<T, Dim, SpaceDim>* mesh = nullptr;
    BemQuadrature rules;  ///< raised for the degrees of the fields
    std::vector<Density> densities;
    std::vector<LayerKernel> kernels;
    CellTree<T, SpaceDim> tree;
    bool smooth = true;  ///< every kernel is smooth: no cell is close
    bool hyper = false;  ///< a kernel is hypersingular
    T decay = 0;         ///< the smallest decay of the kernels
    Sources far, near;   ///< at the rules of degree `degree` (`near_degree` if smooth), and of degree `near_degree`
  };
  /// How a point sees the cells of a layer.
  struct Sight {
    std::vector<Index> near;  ///< in increasing order, as the close cells
    std::vector<CloseCell> close;
    std::optional<Foot<SpaceDim>> foot;  ///< the point is on the interface, or next to it
    /// f(c) for the cells that are not far.
    template <class F>
    void for_each_cell(F&& f) const {
      for (const Index c : near) f(c);
      for (const CloseCell& c : close) f(c.cell);
    }
  };
  /// The work of one task: the functions of each field, made on first use, and buffers.
  struct Work {
    std::vector<std::unique_ptr<Values>> values;
    Sources cell;
    PointMatrix<T, SpaceDim> x, ny, d;
    Matrix<Scalar> kernel;
    Vector<Scalar> row;
    Matrix<Scalar> out;  ///< components x right sides
  };

  Sight look(const Layer& layer, const Point& x) const;
  /// The coefficients of the fields in their spaces, for the right sides from, ..., from + right_sides_ - 1.
  void read_coefficients(const Eigen::Ref<const Matrix<Scalar>>& X, Index from);
  void allocate(const Layer& layer, Sources& s, Index points) const;
  /// Prepares the functions of the fields of the layer on a cell, at a rule or at reference points.
  template <class Points>
  void reinit(const Layer& layer, Work& work, Index cell, const Points& points) const;
  /// Writes the points, the normals and the densities that work.values give after a reinit into the columns first, ...
  /// of s. `weights` replaces the weights of the rule.
  void fill(const Layer& layer, const Work& work, Sources& s, Index first, const Vector<T>* weights) const;
  /// The sources of every cell at the rules of a degree, or of the cells marked in `only`.
  Sources tabulate(const Layer& layer, int degree, const std::vector<char>* only) const;
  /// work.out += weight times the potentials at x of n sources from column `first` on, for the kernels of the layer
  /// that `pick` accepts.
  template <class Pick>
  void add(const Layer& layer, Pick&& pick, const Point& x, const Sources& s, Index first, Index n, T weight,
           Work& work) const;
  /// The far cells, for the kernels without a fast sum.
  void add_far(const Layer& layer, const Sight& sight, const Point& x, Work& work) const;
  void add_close(const Layer& layer, const Sight& sight, const Point& x, Work& work) const;
  void add_layer(const Layer& layer, const Sight& sight, const Point& x, Work& work) const;
  /// Makes the fast sums of the kernels of a layer that the FFM knows, from its far sources to the points.
  void make_sums(Layer& layer, const std::vector<Sight>& sights, PointsIn<T, SpaceDim> points) const;
  /// The fast sums of a layer over the far cells of each point, added to the columns from, ... of the values.
  void add_sums(const Layer& layer, const std::vector<Sight>& sights, Index from, MatrixOut<Scalar>& values) const;

  const Potential<Scalar, Model>& potential_;
  EvaluationOptions options_;
  int threads_;
  std::vector<Layer> layers_;
  std::vector<Matrix<Scalar>> coefficients_;  ///< of each field in its space: functions x (copies x right sides)
  Index right_sides_ = 0;
};

template <class Scalar, class Model>
PotentialEvaluator<Scalar, Model>::PotentialEvaluator(const Potential<Scalar, Model>& potential,
                                                      const EvaluationOptions& options)
    : potential_(potential), options_(options), threads_(worker_count(options.threads, "evaluate")) {
  for (const Term& t : potential.terms()) {
    const auto& field = potential.field(t.trial);
    const auto* mesh = &field.space->mesh();
    auto layer = std::find_if(layers_.begin(), layers_.end(), [&](const Layer& l) { return l.mesh == mesh; });
    if (layer == layers_.end()) {
      layer = layers_.insert(layers_.end(), Layer{});
      layer->mesh = mesh;
      layer->rules = potential.quadrature();
      layer->decay = t.info.decay;
      layer->tree = CellTree<T, SpaceDim>(cell_balls(*mesh));
    }
    const int degree = polynomial_degree(*field.space);
    const BemQuadrature rules = raised(potential.quadrature(), degree, degree);
    layer->rules.degree = std::max(layer->rules.degree, rules.degree);
    layer->rules.near_degree = std::max(layer->rules.near_degree, rules.near_degree);
    layer->smooth = layer->smooth && t.info.singularity == Singularity::none;
    layer->hyper = layer->hyper || t.info.singularity == Singularity::hyper;
    layer->decay = std::min(layer->decay, t.info.decay);
    auto density = std::find_if(layer->densities.begin(), layer->densities.end(),
                                [&](const Density& d) { return d.field == t.trial && d.op == t.trial_op; });
    if (density == layer->densities.end())
      density = layer->densities.insert(
          density, Density{t.trial, t.trial_op, field.copies * field_components(field, t.trial_op, "evaluate")});
    auto kernel = std::find_if(layer->kernels.begin(), layer->kernels.end(), [&](const LayerKernel& k) {
      return k.term->trial_normal == t.trial_normal && k.term->kernel->equals(*t.kernel);
    });
    if (kernel == layer->kernels.end()) {
      layer->kernels.push_back(LayerKernel{&t, {}, {}});
      kernel = layer->kernels.end() - 1;
    }
    // The surface curl uses the normal of the term.
    const T sign = t.trial_op == Operator::curlS ? t.trial_normal : T(1);
    kernel->parts.push_back(
        {static_cast<int>(density - layer->densities.begin()), &t.entries, t.coefficient * Scalar(sign)});
  }
}

template <class Scalar, class Model>
typename PotentialEvaluator<Scalar, Model>::Sight PotentialEvaluator<Scalar, Model>::look(const Layer& layer,
                                                                                          const Point& x) const {
  Sight sight;
  if (layer.smooth) return sight;
  const T reach = layer.rules.degree_rule ? std::numeric_limits<T>::infinity() : T(layer.rules.near);
  const std::vector<CellDistance<T>> cells = layer.tree.within(x, std::max(reach, T(close_distance)));
  sight.close = close_cells(*layer.mesh, cells, layer.tree, x, close_distance);
  sight.foot = find_foot(*layer.mesh, layer.tree, x, sight.close);
  std::size_t next = 0;  // among the close cells
  for (const CellDistance<T>& c : cells) {
    if (next < sight.close.size() && sight.close[next].cell == c.cell)
      ++next;
    else
      sight.near.push_back(c.cell);
  }
  return sight;
}

template <class Scalar, class Model>
void PotentialEvaluator<Scalar, Model>::read_coefficients(const Eigen::Ref<const Matrix<Scalar>>& X, Index from) {
  coefficients_.clear();
  for (int f = 0; f < potential_.num_fields(); ++f) {
    const auto& field = potential_.field(f);
    const Index rows = field_size(field) / field.copies;
    Matrix<Scalar> u(field.space->num_dofs(), field.copies * right_sides_);
    for (Index r = 0; r < right_sides_; ++r)
      for (int copy = 0; copy < field.copies; ++copy) {
        const auto x = X.col(from + r).segment(potential_.offset(f) + copy * rows, rows);
        if (field.basis)
          u.col(field.copies * r + copy) = *field.basis * x;
        else
          u.col(field.copies * r + copy) = x;
      }
    coefficients_.push_back(std::move(u));
  }
}

template <class Scalar, class Model>
void PotentialEvaluator<Scalar, Model>::allocate(const Layer& layer, Sources& s, Index points) const {
  s.points.resize(SpaceDim, points);
  s.normals.resize(SpaceDim, points);
  s.densities.resize(layer.densities.size());
  for (std::size_t k = 0; k < layer.densities.size(); ++k)
    s.densities[k].resize(points, layer.densities[k].components * right_sides_);
}

template <class Scalar, class Model>
template <class Points>
void PotentialEvaluator<Scalar, Model>::reinit(const Layer& layer, Work& work, Index cell, const Points& points) const {
  work.values.resize(coefficients_.size());
  for (std::size_t k = 0; k < layer.densities.size(); ++k) {
    const int field = layer.densities[k].field;
    if (std::any_of(layer.densities.begin(), layer.densities.begin() + static_cast<std::ptrdiff_t>(k),
                    [field](const Density& d) { return d.field == field; }))
      continue;  // done for another operator on the same field
    std::unique_ptr<Values>& v = work.values[static_cast<std::size_t>(field)];
    if (!v) v = std::make_unique<Values>(*potential_.field(field).space);
    v->reinit(cell, points);
  }
}

template <class Scalar, class Model>
void PotentialEvaluator<Scalar, Model>::fill(const Layer& layer, const Work& work, Sources& s, Index first,
                                             const Vector<T>* weights) const {
  const Values& any = *work.values[static_cast<std::size_t>(layer.densities.front().field)];
  const Index n = any.num_points();
  s.points.middleCols(first, n) = any.points();
  s.normals.middleCols(first, n) = any.normals();
  const Vector<T> w = weights ? *weights : Vector<T>(any.weights());
  OperatorValues<T> functions;
  Matrix<Scalar> local, at_points;
  for (std::size_t k = 0; k < layer.densities.size(); ++k) {
    const Density& density = layer.densities[k];
    const Values& v = *work.values[static_cast<std::size_t>(density.field)];
    const Matrix<Scalar>& u = coefficients_[static_cast<std::size_t>(density.field)];
    operator_values(v, density.op, functions);
    local.resize(v.size(), u.cols());
    for (int i = 0; i < v.size(); ++i) local.row(i) = u.row(v.dofs()[i]);
    const int parts = functions.components, copies = density.components / parts;
    for (int c = 0; c < parts; ++c) {
      at_points.noalias() = functions.component(c).transpose() * local;  // points x (copies x right sides)
      for (Index r = 0; r < right_sides_; ++r)
        for (int copy = 0; copy < copies; ++copy)
          s.densities[k].col(density.components * r + copy * parts + c).segment(first, n) =
              at_points.col(copies * r + copy).cwiseProduct(w);
    }
  }
}

template <class Scalar, class Model>
typename PotentialEvaluator<Scalar, Model>::Sources PotentialEvaluator<Scalar, Model>::tabulate(
    const Layer& layer, int degree, const std::vector<char>* only) const {
  Sources s;
  const Index cells = layer.mesh->num_cells();
  s.offset.assign(1, 0);
  for (Index c = 0; c < cells; ++c) {
    const bool wanted = !only || (*only)[static_cast<std::size_t>(c)];
    s.offset.push_back(s.offset.back() + (wanted ? quadrature<T, Dim>(layer.mesh->cell_shape(c), degree).size() : 0));
  }
  allocate(layer, s, s.offset.back());
  constexpr Index block = 64;  // cells per task
  parallel_for((cells + block - 1) / block, threads_, [&](Index b) {
    Work work;
    for (Index c = block * b; c < std::min(cells, block * (b + 1)); ++c) {
      const Index first = s.offset[static_cast<std::size_t>(c)];
      if (first == s.offset[static_cast<std::size_t>(c) + 1]) continue;
      reinit(layer, work, c, quadrature<T, Dim>(layer.mesh->cell_shape(c), degree));
      fill(layer, work, s, first, nullptr);
    }
  });
  return s;
}

template <class Scalar, class Model>
template <class Pick>
void PotentialEvaluator<Scalar, Model>::add(const Layer& layer, Pick&& pick, const Point& x, const Sources& s,
                                            Index first, Index n, T weight, Work& work) const {
  constexpr Index piece = 1024;  // sources at once, so that the buffers stay in the cache
  static const PointMatrix<T, SpaceDim> no_normal =
      PointMatrix<T, SpaceDim>::Constant(SpaceDim, piece, std::numeric_limits<T>::quiet_NaN());
  for (Index done = 0; done < n; done += piece) {
    const Index m = std::min(piece, n - done), from = first + done;
    const auto y = s.points.middleCols(from, m);
    work.x = x.replicate(1, m);
    work.d = work.x - y;
    for (const LayerKernel& k : layer.kernels) {
      if (!pick(k)) continue;
      const Term& t = *k.term;
      work.ny = t.trial_normal * s.normals.middleCols(from, m);
      work.kernel.setZero(Index(t.kernel_rows) * t.kernel_cols, m);
      t.kernel->evaluate(KernelPoints<T, SpaceDim>{work.x, y, no_normal.leftCols(m), work.ny, work.d}, work.kernel);
      int source = -1;  // the entry of the kernel that work.row holds
      for (const typename LayerKernel::Part& part : k.parts) {
        const Matrix<Scalar>& density = s.densities[static_cast<std::size_t>(part.density)];
        const int components = layer.densities[static_cast<std::size_t>(part.density)].components;
        for (const ProductEntry& e : *part.entries) {
          if (e.source != source) {
            work.row = work.kernel.row(e.source).transpose();
            source = e.source;
          }
          const Scalar factor = part.factor * Scalar(weight * T(e.sign));
          for (Index r = 0; r < right_sides_; ++r)
            work.out(e.alpha, r) +=
                factor * work.row.cwiseProduct(density.col(components * r + e.beta).segment(from, m)).sum();
        }
      }
    }
  }
}

template <class Scalar, class Model>
void PotentialEvaluator<Scalar, Model>::add_close(const Layer& layer, const Sight& sight, const Point& x,
                                                  Work& work) const {
  // A hypersingular kernel amplifies the error of the rule like 1 / distance, and the extrapolation by 7.
  const int extra = (layer.hyper ? 2 : 0) + (!sight.foot ? 0 : layer.hyper ? 4 : 2);
  const int n = layer.rules.near_degree / 2 + 2 + extra;
  // Where the cells are evaluated: at the point itself, or at 1, 2 and 3 steps from the surface, with the weights of
  // the polynomial of degree 2 at the distance t of the point, in steps. On the surface, t = 0, on each side for the
  // terms of its medium; next to it, on the line from the foot to the point.
  struct Target {
    Eigen::Matrix<double, SpaceDim, 1> x;
    T weight;
    int side;
  };
  std::vector<Target> targets;
  if (!sight.foot) {
    targets.push_back({x.template cast<double>(), T(1), 0});
  } else {
    const Foot<SpaceDim>& foot = *sight.foot;
    const double step = foot_step<T> * foot.size, t = foot.distance / step;
    const double weights[3] = {(2 - t) * (3 - t) / 2, (t - 1) * (3 - t), (t - 1) * (t - 2) / 2};
    const auto line = [&](const Eigen::Matrix<double, SpaceDim, 1>& direction, int side) {
      for (int j = 0; j < 3; ++j)
        targets.push_back({foot.point + (j + 1) * step * direction, static_cast<T>(weights[j]), side});
    };
    if (foot.distance > 0) {
      line((x.template cast<double>() - foot.point).normalized(), 0);
    } else {
      for (const int side : {1, -1})  // the normals of the terms point out of their medium
        if (std::any_of(layer.kernels.begin(), layer.kernels.end(),
                        [side](const LayerKernel& k) { return (k.term->trial_normal > 0) == (side > 0); }))
          line(-side * foot.normal, side);
    }
  }
  for (const CloseCell& c : sight.close) {
    const singular::GeoView cell = cell_view(*layer.mesh, c.cell);
    for (const Target& target : targets) {
      const singular::PointRule rule =
          singular::point_rule(cell, sight.foot ? singular::closest_point(cell, target.x) : c.foot, n);
      reinit(layer, work, c.cell, PointMatrix<T, Dim>(rule.u.template cast<T>()));
      allocate(layer, work.cell, rule.u.cols());
      // At arbitrary points, the weights of the spaces are the measures alone.
      const Values& any = *work.values[static_cast<std::size_t>(layer.densities.front().field)];
      const Vector<T> weights = rule.w.template cast<T>().cwiseProduct(any.weights());
      fill(layer, work, work.cell, 0, &weights);
      const auto pick = [&target](const LayerKernel& k) {
        return target.side == 0 || (k.term->trial_normal > 0) == (target.side > 0);
      };
      add(layer, pick, target.x.template cast<T>(), work.cell, 0, rule.u.cols(), target.weight, work);
    }
  }
}

template <class Scalar, class Model>
void PotentialEvaluator<Scalar, Model>::add_far(const Layer& layer, const Sight& sight, const Point& x,
                                                Work& work) const {
  const auto pick = [](const LayerKernel& k) { return !k.fast(); };
  if (std::none_of(layer.kernels.begin(), layer.kernels.end(), pick)) return;
  // Beyond this distance, every kernel is negligible, as in the assembly of the operators.
  const T reach = layer.decay > 0 ? T(-std::log(GroupAssembler<Scalar, Model>::negligible_tolerance)) / layer.decay
                                  : std::numeric_limits<T>::infinity();
  const auto run = [&](Index first, Index last) {  // the cells [first, last)
    const Index begin = layer.far.offset[static_cast<std::size_t>(first)];
    add(layer, pick, x, layer.far, begin, layer.far.offset[static_cast<std::size_t>(last)] - begin, T(1), work);
  };
  const Index cells = layer.mesh->num_cells();
  std::size_t near = 0, close = 0;  // the next ones
  Index first = 0;                  // of the current run
  for (Index c = 0; c <= cells; ++c) {
    bool out = c == cells;
    if (near < sight.near.size() && sight.near[near] == c) ++near, out = true;
    if (close < sight.close.size() && sight.close[close].cell == c) ++close, out = true;
    if (!out && layer.decay > 0) out = layer.tree.distance(c, x) > reach;
    if (!out) continue;
    if (c > first) run(first, c);
    first = c + 1;
  }
}

template <class Scalar, class Model>
void PotentialEvaluator<Scalar, Model>::make_sums(Layer& layer, const std::vector<Sight>& sights,
                                                  PointsIn<T, SpaceDim> points) const {
  if (layer.smooth || layer.rules.degree_rule) return;
  Matrix<double> x = points.template cast<double>();
  const Matrix<double> y = layer.far.points.template cast<double>();
  // The sums hold the sources of the cells that are not far, until add_sums takes them away. A source at a tiny
  // distance would leave the rounding errors of a huge value: the point moves onto it, where the kernels of the sums
  // are finite. The far cells see the point move by 1e-6 of a cell at most.
  constexpr double tiny = 1e-6;  // diameters of the cell
  parallel_for(x.cols(), threads_, [&](Index j) {
    sights[static_cast<std::size_t>(j)].for_each_cell([&](Index c) {
      const double radius = tiny * double(layer.tree.balls().diameter(c));
      const std::size_t cell = static_cast<std::size_t>(c);
      for (Index q = layer.far.offset[cell]; q < layer.far.offset[cell + 1]; ++q)
        if ((x.col(j) - y.col(q)).norm() < radius) x.col(j) = y.col(q);
    });
  });
  for (LayerKernel& k : layer.kernels) {
    const std::optional<GreenFunction> green = k.term->kernel->green();
    if (!green) continue;
    const int axes = green->part == KernelPart::gradient_x ? SpaceDim : 1;
    Matrix<double> normals(SpaceDim, 0);
    if (green->part == KernelPart::normal_y)
      normals = double(k.term->trial_normal) * layer.far.normals.template cast<double>();
    for (int axis = 0; axis < axes; ++axis) {
      k.sums.push_back(FastSum::make(*green, axis, x, y, normals, options_.tolerance, threads_));
      if (k.sums.back()) continue;
      k.sums.clear();
      break;
    }
  }
}

template <class Scalar, class Model>
void PotentialEvaluator<Scalar, Model>::add_sums(const Layer& layer, const std::vector<Sight>& sights, Index from,
                                                 MatrixOut<Scalar>& values) const {
  using Complex = std::complex<double>;
  const int components = potential_.components();
  for (const LayerKernel& k : layer.kernels)
    for (std::size_t axis = 0; axis < k.sums.size(); ++axis) {
      // One column per component of the potential that this entry of the kernel reaches, and right side.
      std::vector<int> reached;
      for (const typename LayerKernel::Part& part : k.parts)
        for (const ProductEntry& e : *part.entries)
          if (e.source == static_cast<int>(axis) && std::find(reached.begin(), reached.end(), e.alpha) == reached.end())
            reached.push_back(e.alpha);
      const Index columns = static_cast<Index>(reached.size()) * right_sides_;
      Matrix<Complex> q = Matrix<Complex>::Zero(layer.far.points.cols(), columns);
      for (const typename LayerKernel::Part& part : k.parts) {
        const Matrix<Scalar>& density = layer.far.densities[static_cast<std::size_t>(part.density)];
        const int parts = layer.densities[static_cast<std::size_t>(part.density)].components;
        for (const ProductEntry& e : *part.entries) {
          if (e.source != static_cast<int>(axis)) continue;
          const Index at = std::find(reached.begin(), reached.end(), e.alpha) - reached.begin();
          for (Index r = 0; r < right_sides_; ++r)
            q.col(at * right_sides_ + r) +=
                (part.factor * Scalar(T(e.sign)) * density.col(parts * r + e.beta)).template cast<Complex>();
        }
      }
      const Index n = values.rows() / components;
      Matrix<Complex> v = Matrix<Complex>::Zero(n, columns);
      k.sums[axis]->add(q, v);
      parallel_for(n, threads_, [&](Index j) {
        sights[static_cast<std::size_t>(j)].for_each_cell([&](Index c) {
          const std::size_t cell = static_cast<std::size_t>(c);
          k.sums[axis]->remove(j, layer.far.offset[cell], layer.far.offset[cell + 1], q, v);
        });
      });
      for (std::size_t at = 0; at < reached.size(); ++at)
        for (Index r = 0; r < right_sides_; ++r) {
          const auto sum = v.col(static_cast<Index>(at) * right_sides_ + r);
          for (Index j = 0; j < n; ++j) {
            Scalar& value = values(components * j + reached[at], from + r);
            if constexpr (std::is_same_v<Scalar, T>)
              value += static_cast<T>(sum(j).real());
            else
              value += static_cast<Scalar>(sum(j));
          }
        }
    }
}

template <class Scalar, class Model>
void PotentialEvaluator<Scalar, Model>::add_layer(const Layer& layer, const Sight& sight, const Point& x,
                                                  Work& work) const {
  const auto all = [](const LayerKernel&) { return true; };
  add_far(layer, sight, x, work);
  for (const Index c : sight.near) {
    if (!layer.rules.degree_rule) {
      const Index begin = layer.near.offset[static_cast<std::size_t>(c)];
      add(layer, all, x, layer.near, begin, layer.near.offset[static_cast<std::size_t>(c) + 1] - begin, T(1), work);
      continue;
    }
    // A rule of the user: the point is a cell of diameter 0. The cell is not close, even if its ball is.
    const double h = double(layer.tree.balls().diameter(c)), distance = double(layer.tree.distance(c, x));
    const int degree = layer.rules.degree_rule(std::max(distance, close_distance * h), 0, h);
    const QuadratureRule<T, Dim>& rule = quadrature<T, Dim>(layer.mesh->cell_shape(c), degree);
    reinit(layer, work, c, rule);
    allocate(layer, work.cell, rule.size());
    fill(layer, work, work.cell, 0, nullptr);
    add(layer, all, x, work.cell, 0, rule.size(), T(1), work);
  }
  if (!sight.close.empty()) add_close(layer, sight, x, work);
}

template <class Scalar, class Model>
void PotentialEvaluator<Scalar, Model>::run(PointsIn<T, SpaceDim> points, Eigen::Ref<const Matrix<Scalar>> X,
                                            MatrixOut<Scalar> values) {
  const Index n = points.cols();
  if (n == 0 || X.cols() == 0 || layers_.empty()) return;
  constexpr Index block = 8;  // points per task
  const auto tasks = [&](auto&& f) {
    parallel_for((n + block - 1) / block, threads_, [&](Index b) { f(block * b, std::min(n, block * (b + 1))); });
  };
  std::vector<std::vector<Sight>> sights(layers_.size());
  std::vector<std::vector<char>> near(layers_.size());  // the cells that some point sees as near
  for (std::size_t l = 0; l < layers_.size(); ++l) {
    sights[l].resize(static_cast<std::size_t>(n));
    tasks([&](Index first, Index last) {
      for (Index j = first; j < last; ++j) sights[l][static_cast<std::size_t>(j)] = look(layers_[l], points.col(j));
    });
    near[l].assign(static_cast<std::size_t>(layers_[l].mesh->num_cells()), 0);
    for (const Sight& s : sights[l])
      for (const Index c : s.near) near[l][static_cast<std::size_t>(c)] = 1;
  }
  // Right sides at once, which bounds the memory of the densities; those of the FFM count for each component.
  const bool ffm = options_.method == Evaluation::ffm;
  const Index group = ffm ? std::max(1, 32 / potential_.components()) : 32;
  for (Index from = 0; from < X.cols(); from += group) {
    right_sides_ = std::min(group, X.cols() - from);
    read_coefficients(X, from);
    for (std::size_t l = 0; l < layers_.size(); ++l) {
      Layer& layer = layers_[l];
      if (!layer.rules.degree_rule || layer.smooth)
        layer.far = tabulate(layer, layer.smooth ? layer.rules.near_degree : layer.rules.degree, nullptr);
      if (!layer.rules.degree_rule) layer.near = tabulate(layer, layer.rules.near_degree, &near[l]);
      if (!ffm) continue;
      if (from == 0) make_sums(layer, sights[l], points);
      add_sums(layer, sights[l], from, values);
    }
    tasks([&](Index first, Index last) {
      Work work;
      for (Index j = first; j < last; ++j) {
        work.out.setZero(potential_.components(), right_sides_);
        for (std::size_t l = 0; l < layers_.size(); ++l)
          add_layer(layers_[l], sights[l][static_cast<std::size_t>(j)], points.col(j), work);
        values.block(potential_.components() * j, from, potential_.components(), right_sides_) += work.out;
      }
    });
  }
}

}  // namespace fe::detail
