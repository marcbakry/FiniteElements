#pragma once
/// \file
/// Systems of several spaces and products: the members are numbered one after the other, and a list of forms between
/// members is assembled into one storage at their offsets. A system is needed only when its spaces live on different
/// meshes, such as a volume space and a multiplier on the boundary; a single space or a single product is assembled
/// directly with the functions of assemble.hpp.

#include <array>
#include <cstddef>
#include <initializer_list>
#include <memory>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "fe/assembly/assemble.hpp"

namespace fe {

template <class T, int SpaceDim>
class System;
template <class Scalar, class T, int SpaceDim>
class BilinearFormRef;
template <class Scalar, class T, int SpaceDim>
class LinearFormRef;

namespace detail {
struct SystemAccess;
}  // namespace detail

/// Spaces and products on one mesh and on meshes derived from it, numbered one after the other: member k holds the
/// unknowns offset(k) to offset(k) + size(k) - 1. Each member keeps its own numbering inside its range. The system
/// keeps the addresses of its members and copies nothing: they must outlive it. It can be moved, not copied.
template <class T, int SpaceDim>
class System {
 public:
  System() = default;
  System(System&&) noexcept = default;
  System& operator=(System&&) noexcept = default;
  System(const System&) = delete;
  System& operator=(const System&) = delete;

  /// Adds a member at the end and returns its index. Throws std::invalid_argument if the object is already a member.
  template <int Dim>
  int add(const FunctionSpace<T, Dim, SpaceDim>& space) {
    return add_member(&space, space.num_dofs(), {0});
  }
  template <int Dim>
  int add(const ProductSpace<T, Dim, SpaceDim>& product) {
    std::vector<Index> fields;
    for (int f = 0; f < product.num_fields(); ++f) fields.push_back(product.offset(f));
    return add_member(&product, product.num_dofs(), fields);
  }
  /// A system keeps the addresses of its members: temporaries are refused.
  template <int Dim>
  int add(const FunctionSpace<T, Dim, SpaceDim>&&) = delete;
  template <int Dim>
  int add(const ProductSpace<T, Dim, SpaceDim>&&) = delete;

  int num_members() const noexcept { return static_cast<int>(members_.size()); }
  /// The unknowns of every member.
  Index num_dofs() const noexcept { return members_.empty() ? 0 : members_.back().offset + members_.back().size; }
  /// The first unknown of a member: the `first` of module 4's functions. Throws std::invalid_argument if the member is
  /// out of range (as size and first_block).
  Index offset(int member) const { return members_[check(member, "System::offset")].offset; }
  Index size(int member) const { return members_[check(member, "System::size")].size; }
  /// One block per field of every member, a plain space being one field: the fields of the blocks of assemble.hpp.
  int num_blocks() const noexcept { return static_cast<int>(blocks_.size()); }
  /// The block of the first field of a member.
  int first_block(int member) const { return members_[check(member, "System::first_block")].first_block; }

 private:
  friend struct detail::SystemAccess;

  struct Member {
    const void* space;
    Index offset;
    Index size;
    int first_block;
  };

  std::size_t check(int member, const char* function) const {
    if (member < 0 || member >= num_members())
      detail::invalid_argument(std::string(function) + ": member " + std::to_string(member) + " out of range (" +
                               std::to_string(num_members()) + " members)");
    return static_cast<std::size_t>(member);
  }

  /// The member at `space`, or -1.
  int find(const void* space) const noexcept {
    for (std::size_t k = 0; k < members_.size(); ++k)
      if (members_[k].space == space) return static_cast<int>(k);
    return -1;
  }

  int add_member(const void* space, Index size, const std::vector<Index>& fields) {
    const int existing = find(space);
    if (existing >= 0)
      detail::invalid_argument("System::add: the space is already member " + std::to_string(existing) +
                               " of the system");
    const Index offset = num_dofs();
    members_.push_back(Member{space, offset, size, num_blocks()});
    for (const Index f : fields) blocks_.push_back(offset + f);
    return num_members() - 1;
  }

  std::vector<Member> members_;
  std::vector<Index> blocks_;  ///< the first unknown of each block
};

namespace detail {

/// A sink of local matrices whose storage type is erased: the forms of a system have their own types, which are erased
/// in turn, so the two meet through a function pointer called once per local matrix. The DOFs are shifted by the
/// offsets of the members of the form.
template <class Scalar>
struct ErasedSink {
  void* inner;
  void (*add)(void* inner, Span<Index> rows, Span<Index> cols, const Scalar* values);
  Index row_offset;
  Index col_offset;
  std::vector<Index> rows, cols;
};

/// The same for right sides.
template <class Scalar>
struct ErasedRhs {
  void* inner;
  void (*add)(void* inner, Span<Index> rows, const Scalar* values, int columns);
  Index offset;
  std::vector<Index> rows;
};

inline Span<Index> shifted(Span<Index> dofs, Index offset, std::vector<Index>& out) {
  out.resize(static_cast<std::size_t>(dofs.size()));
  for (Index i = 0; i < dofs.size(); ++i) out[static_cast<std::size_t>(i)] = dofs[i] + offset;
  return Span<Index>(out.data(), dofs.size());
}

template <class Scalar>
void add_local(ErasedSink<Scalar>& sink, Span<Index> rows, Span<Index> cols, const Scalar* values) {
  sink.add(sink.inner, shifted(rows, sink.row_offset, sink.rows), shifted(cols, sink.col_offset, sink.cols), values);
}

template <class Scalar>
void add_local_rhs(ErasedRhs<Scalar>& B, Span<Index> rows, const Scalar* values, int columns) {
  B.add(B.inner, shifted(rows, B.offset, B.rows), values, columns);
}

/// The engine of assembly of one form, or of a bilinear form and a linear form in one pass, behind a virtual
/// interface.
template <class Scalar>
class SystemPart {
 public:
  virtual ~SystemPart() = default;
  /// Calls f(context, rows, cols) with the DOFs of every local matrix, in the numbering of the spaces.
  virtual void blocks(void* context, void (*f)(void*, Span<Index>, Span<Index>)) const = 0;
  /// Adds the local matrices to A and the right sides to B; either may be null.
  virtual void run(ErasedSink<Scalar>* A, ErasedRhs<Scalar>* B) const = 0;
};

template <class Scalar, class TestSpace, class TrialSpace>
class SystemPartOf final : public SystemPart<Scalar> {
 public:
  SystemPartOf(const BilinearForm<Scalar, TestSpace, TrialSpace>* a, const LinearForm<Scalar, TestSpace>* l,
               int threads, const char* where)
      : engine_(a, l, threads, where) {}

  void blocks(void* context, void (*f)(void*, Span<Index>, Span<Index>)) const override {
    engine_.blocks([context, f](Span<Index> rows, Span<Index> cols) { f(context, rows, cols); });
  }

  void run(ErasedSink<Scalar>* A, ErasedRhs<Scalar>* B) const override {
    NoSink none;
    if (A != nullptr && B != nullptr)
      engine_.run(*A, *B);
    else if (A != nullptr)
      engine_.run(*A, none);
    else if (B != nullptr)
      engine_.run(none, *B);
  }

 private:
  Assembler<Scalar, TestSpace, TrialSpace> engine_;
};

/// Makes the part of a bilinear form a, a linear form l on its test space, or both (either may be null).
template <class Scalar>
using MakePart = std::unique_ptr<SystemPart<Scalar>> (*)(const void* a, const void* l, int threads,
                                                         const char* where);

template <class Scalar, class TestSpace, class TrialSpace>
std::unique_ptr<SystemPart<Scalar>> make_part(const void* a, const void* l, int threads, const char* where) {
  return std::make_unique<SystemPartOf<Scalar, TestSpace, TrialSpace>>(
      static_cast<const BilinearForm<Scalar, TestSpace, TrialSpace>*>(a),
      static_cast<const LinearForm<Scalar, TestSpace>*>(l), threads, where);
}

/// A distinct address per type, to check that two erased spaces have the same type.
template <class X>
struct TypeTag {
  static constexpr char id = 0;
};

template <class Space, class T, int SpaceDim>
constexpr void check_member_type() {
  static_assert(std::is_same_v<typename SpaceTraits<Space>::Real, T> && SpaceTraits<Space>::space_dim == SpaceDim,
                "System: the spaces of the forms must have the scalar type and the space dimension of the system");
}

}  // namespace detail

/// A reference to a bilinear form whose spaces have the types T and SpaceDim of a system, whatever their dimensions,
/// so that forms between members of different dimensions fit in one list. It is converted implicitly from the form,
/// keeps its address and copies nothing.
template <class Scalar, class T, int SpaceDim>
class BilinearFormRef {
 public:
  template <class TestSpace, class TrialSpace>
  BilinearFormRef(const BilinearForm<Scalar, TestSpace, TrialSpace>& form) noexcept  // NOLINT: implicit on purpose
      : form_(&form),
        test_(&form.test()),
        trial_(&form.trial()),
        test_type_(&detail::TypeTag<TestSpace>::id),
        degree_(form.degree()),
        make_(&detail::make_part<Scalar, TestSpace, TrialSpace>) {
    detail::check_member_type<TestSpace, T, SpaceDim>();
  }

 private:
  friend struct detail::SystemAccess;
  const void* form_;
  const void* test_;
  const void* trial_;
  const void* test_type_;
  int degree_;
  detail::MakePart<Scalar> make_;
};

/// The same for a linear form.
template <class Scalar, class T, int SpaceDim>
class LinearFormRef {
 public:
  template <class TestSpace>
  LinearFormRef(const LinearForm<Scalar, TestSpace>& form) noexcept  // NOLINT: implicit on purpose
      : form_(&form),
        test_(&form.test()),
        test_type_(&detail::TypeTag<TestSpace>::id),
        degree_(form.degree()),
        columns_(form.columns()),
        make_(&detail::make_part<Scalar, TestSpace, TestSpace>) {
    detail::check_member_type<TestSpace, T, SpaceDim>();
  }

 private:
  friend struct detail::SystemAccess;
  const void* form_;
  const void* test_;
  const void* test_type_;
  int degree_;
  int columns_;
  detail::MakePart<Scalar> make_;
};

/// Assembles a list of bilinear forms between members of a system into one square storage of assemble.hpp, and a
/// list of linear forms on members into the right sides B, at the offsets of their members, which the system finds by
/// the addresses of the forms' spaces. The forms keep their own rules: each one integrates on its own domains with its
/// own degree. Pairs of members without a form give zero blocks, and a pair with several forms gets their sum. The
/// blocks of a vector of blocks are those of the system: num_blocks() x num_blocks(). B has num_dofs() rows and the
/// columns of the linear forms, which must all have the same number of columns (no column without a linear form). A
/// linear form whose space is that of a bilinear form, as both its test and trial space, with the same degree, is
/// assembled in the same pass as the first such form. Throws std::invalid_argument if a space of a form is not a
/// member, if the linear forms have different numbers of columns, and for the reasons of the functions of
/// assemble.hpp.
template <class Scalar, class T, int SpaceDim, class Storage>
void assemble(const System<T, SpaceDim>& system,
              detail::NoDeduction<std::initializer_list<BilinearFormRef<Scalar, T, SpaceDim>>> forms,
              detail::NoDeduction<std::initializer_list<LinearFormRef<Scalar, T, SpaceDim>>> loads, Storage&& A,
              Matrix<Scalar>& B, const AssemblyOptions& options = {});

/// The same with constraints on the whole system (num_dofs() unknowns, each member placed with first = offset(member)
/// in the functions of module 4), applied during assembly as in assemble.hpp. Without a linear form, B has no column
/// and the values g of the constraints are not used. Throws std::invalid_argument also if the constraints are not
/// closed or do not have the unknowns of the system.
template <class Scalar, class T, int SpaceDim, class Storage>
void assemble(const System<T, SpaceDim>& system,
              detail::NoDeduction<std::initializer_list<BilinearFormRef<Scalar, T, SpaceDim>>> forms,
              detail::NoDeduction<std::initializer_list<LinearFormRef<Scalar, T, SpaceDim>>> loads,
              const AffineConstraints<Scalar>& constraints, ConstraintMethod method, Storage&& A, Matrix<Scalar>& B,
              const AssemblyOptions& options = {});

namespace detail {

struct SystemAccess {
  template <class T, int SpaceDim>
  static int find(const System<T, SpaceDim>& system, const void* space) noexcept {
    return system.find(space);
  }
  /// The first unknown of each block, then num_dofs().
  template <class T, int SpaceDim>
  static std::vector<Index> block_starts(const System<T, SpaceDim>& system) {
    std::vector<Index> starts = system.blocks_;
    starts.push_back(system.num_dofs());
    return starts;
  }
  // The fields of the references.
  template <class Ref>
  static const void* form_of(const Ref& r) noexcept {
    return r.form_;
  }
  template <class Ref>
  static const void* test_of(const Ref& r) noexcept {
    return r.test_;
  }
  template <class Scalar, class T, int SpaceDim>
  static const void* trial_of(const BilinearFormRef<Scalar, T, SpaceDim>& r) noexcept {
    return r.trial_;
  }
  template <class Ref>
  static const void* test_type_of(const Ref& r) noexcept {
    return r.test_type_;
  }
  template <class Ref>
  static int degree_of(const Ref& r) noexcept {
    return r.degree_;
  }
  template <class Scalar, class T, int SpaceDim>
  static int columns_of(const LinearFormRef<Scalar, T, SpaceDim>& r) noexcept {
    return r.columns_;
  }
  template <class Ref>
  static auto make_of(const Ref& r) noexcept {
    return r.make_;
  }
};

/// The engine of a system: the parts of its forms, each placed at the offsets of its members. It gives the storages
/// of storage.hpp what an Assembler gives them: the sizes, the first unknowns of the blocks and the couplings.
template <class Scalar, class T, int SpaceDim>
class SystemEngine {
 public:
  SystemEngine(const System<T, SpaceDim>& system, std::initializer_list<BilinearFormRef<Scalar, T, SpaceDim>> forms,
               std::initializer_list<LinearFormRef<Scalar, T, SpaceDim>> loads, int threads, const char* where)
      : starts_(SystemAccess::block_starts(system)) {
    thread_count(threads, where);
    // The members of every form, and the columns of the linear forms, checked before any part is built.
    const auto member = [&](const void* space, const std::string& what) {
      const int k = SystemAccess::find(system, space);
      if (k < 0) invalid_argument(std::string(where) + ": the " + what + " is not a member of the system");
      return system.offset(k);
    };
    std::vector<std::array<Index, 2>> form_offsets;
    int k = 0;
    for (const auto& a : forms) {
      form_offsets.push_back({member(SystemAccess::test_of(a), "test space of form " + std::to_string(k)),
                              member(SystemAccess::trial_of(a), "trial space of form " + std::to_string(k))});
      ++k;
    }
    std::vector<Index> load_offsets;
    k = 0;
    for (const auto& l : loads) {
      load_offsets.push_back(member(SystemAccess::test_of(l), "space of linear form " + std::to_string(k)));
      const int c = SystemAccess::columns_of(l);
      if (k == 0) columns_ = c;
      if (c != columns_)
        invalid_argument(std::string(where) + ": linear form " + std::to_string(k) + " has " + std::to_string(c) +
                         " columns, and linear form 0 has " + std::to_string(columns_));
      ++k;
    }
    // Each linear form goes with the first bilinear form on its space alone, of the same degree, if any.
    std::vector<const LinearFormRef<Scalar, T, SpaceDim>*> paired(forms.size(), nullptr);
    std::vector<bool> alone;
    for (const auto& l : loads) {
      bool found = false;
      std::size_t f = 0;
      for (const auto& a : forms) {
        if (!found && paired[f] == nullptr && SystemAccess::test_of(a) == SystemAccess::test_of(l) &&
            SystemAccess::trial_of(a) == SystemAccess::test_of(l) &&
            SystemAccess::test_type_of(a) == SystemAccess::test_type_of(l) &&
            SystemAccess::degree_of(a) == SystemAccess::degree_of(l)) {
          paired[f] = &l;
          found = true;
        }
        ++f;
      }
      alone.push_back(!found);
    }
    std::size_t f = 0;
    for (const auto& a : forms) {
      const auto* l = paired[f];
      parts_.push_back(Part{SystemAccess::make_of(a)(SystemAccess::form_of(a), l ? SystemAccess::form_of(*l) : nullptr,
                                                     threads, where),
                            form_offsets[f][0], form_offsets[f][1], true, l != nullptr});
      ++f;
    }
    std::size_t j = 0;
    for (const auto& l : loads) {
      if (alone[j])
        parts_.push_back(Part{SystemAccess::make_of(l)(nullptr, SystemAccess::form_of(l), threads, where),
                              load_offsets[j], 0, false, true});
      ++j;
    }
  }

  Index rows() const noexcept { return starts_.back(); }
  Index cols() const noexcept { return starts_.back(); }
  int columns() const noexcept { return columns_; }
  std::vector<Index> row_starts() const { return starts_; }
  std::vector<Index> col_starts() const { return starts_; }

  /// Calls f(rows, cols) with the unknowns of every local matrix of the bilinear forms.
  template <class F>
  void blocks(F&& f) const {
    std::vector<Index> rows, cols;
    for (const Part& p : parts_) {
      if (!p.matrix) continue;
      auto call = [&](Span<Index> r, Span<Index> c) {
        f(shifted(r, p.row_offset, rows), shifted(c, p.col_offset, cols));
      };
      using Call = decltype(call);
      p.part->blocks(&call, [](void* context, Span<Index> r, Span<Index> c) { (*static_cast<Call*>(context))(r, c); });
    }
  }

  /// Adds every local matrix through A and every local right side through B, part after part.
  template <class MatrixSink, class RhsSink>
  void run(MatrixSink& A, RhsSink& B) const {
    for (const Part& p : parts_) {
      ErasedSink<Scalar> sink{&A,
                              [](void* s, Span<Index> r, Span<Index> c, const Scalar* v) {
                                add_local(*static_cast<MatrixSink*>(s), r, c, v);
                              },
                              p.row_offset, p.col_offset, {}, {}};
      ErasedRhs<Scalar> rhs{&B,
                            [](void* s, Span<Index> r, const Scalar* v, int columns) {
                              add_local_rhs(*static_cast<RhsSink*>(s), r, v, columns);
                            },
                            p.row_offset, {}};
      p.part->run(p.matrix ? &sink : nullptr, p.rhs ? &rhs : nullptr);
    }
  }

 private:
  struct Part {
    std::unique_ptr<SystemPart<Scalar>> part;
    Index row_offset, col_offset;
    bool matrix, rhs;
  };
  std::vector<Index> starts_;
  std::vector<Part> parts_;
  int columns_ = 0;
};

}  // namespace detail

template <class Scalar, class T, int SpaceDim, class Storage>
void assemble(const System<T, SpaceDim>& system,
              detail::NoDeduction<std::initializer_list<BilinearFormRef<Scalar, T, SpaceDim>>> forms,
              detail::NoDeduction<std::initializer_list<LinearFormRef<Scalar, T, SpaceDim>>> loads, Storage&& A,
              Matrix<Scalar>& B, const AssemblyOptions& options) {
  detail::check_storage<Scalar, Storage>();
  const char* where = "assemble";
  const detail::SystemEngine<Scalar, T, SpaceDim> engine(system, forms, loads, options.threads, where);
  // The right sides are checked before the matrix gets its pattern, so that nothing is written if either is wrong.
  if (B.size() != 0) detail::prepare_dense(B, engine.rows(), engine.columns(), "the right sides", where);
  auto sink = detail::matrix_sink(A, engine, where);
  detail::prepare_dense(B, engine.rows(), engine.columns(), "the right sides", where);
  engine.run(sink, B);
}

template <class Scalar, class T, int SpaceDim, class Storage>
void assemble(const System<T, SpaceDim>& system,
              detail::NoDeduction<std::initializer_list<BilinearFormRef<Scalar, T, SpaceDim>>> forms,
              detail::NoDeduction<std::initializer_list<LinearFormRef<Scalar, T, SpaceDim>>> loads,
              const AffineConstraints<Scalar>& constraints, ConstraintMethod method, Storage&& A, Matrix<Scalar>& B,
              const AssemblyOptions& options) {
  detail::check_storage<Scalar, Storage>();
  const char* where = "assemble";
  const detail::ConstraintMap<Scalar> map(constraints, method == ConstraintMethod::reduction, true, where);
  if (map.num_dofs() != system.num_dofs())
    detail::invalid_argument(std::string(where) + ": the constraints have " + std::to_string(map.num_dofs()) +
                             " unknowns, and the system has " + std::to_string(system.num_dofs()));
  const detail::SystemEngine<Scalar, T, SpaceDim> engine(system, forms, loads, options.threads, where);
  const detail::ConstrainedEngine<detail::SystemEngine<Scalar, T, SpaceDim>, Scalar> view{&engine, &map};
  if (B.size() != 0) detail::prepare_dense(B, map.size(), engine.columns(), "the right sides", where);
  using Sink = decltype(detail::matrix_sink(A, view, where));
  detail::ConstrainedSink<Scalar, Sink> sink(detail::matrix_sink(A, view, where), map, &B);
  detail::prepare_dense(B, map.size(), engine.columns(), "the right sides", where);
  detail::ConstrainedRhs<Scalar> rhs{&B, &map};
  engine.run(sink, rhs);
  sink.finish();
}

}  // namespace fe
