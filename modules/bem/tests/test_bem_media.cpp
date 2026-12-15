// Tests of the media and of the model: the factories and their derived coefficients, real and complex, the accessors of
// each kind and their errors, and the checks of the model.

#include <gtest/gtest.h>

#include <complex>
#include <stdexcept>

#include "bem_test_helpers.hpp"

namespace fe {
namespace {

using C = std::complex<double>;

TEST(BemMedia, Acoustic) {
  const Medium<C> water = Medium<C>::acoustic(3, 1500, 1500, 1000);
  EXPECT_EQ(water.id(), 3);
  EXPECT_EQ(water.kind(), MediumKind::acoustic);
  EXPECT_TRUE(water.has_field());
  EXPECT_NEAR(std::abs(water.wavenumber() - C(2 * test::pi)), 0, 1e-14);  // k = omega / c
  EXPECT_EQ(water.impedance(), C(1.5e6));
  EXPECT_EQ(water.density(), C(1000));
  EXPECT_EQ(water.frequency(), 1500);
  // A lossy fluid: complex celerity, Im k > 0 with the convention exp(-i omega t).
  const Medium<C> lossy = Medium<C>::acoustic(4, 100, C(340, -3.4), 1.2);
  EXPECT_GT(lossy.wavenumber().imag(), 0);
  // Real coefficients, frequency 0: k = 0.
  const Medium<double> still = Medium<double>::acoustic(5, 0, 340, 1.2);
  EXPECT_EQ(still.wavenumber(), 0.0);
  EXPECT_THROW(Medium<C>::acoustic(1, -1, 340, 1.2), std::invalid_argument);
  EXPECT_THROW(Medium<C>::acoustic(1, 100, 0, 1.2), std::invalid_argument);
  EXPECT_THROW(water.permittivity(), std::invalid_argument);
  EXPECT_THROW(water.lame_mu(), std::invalid_argument);
}

TEST(BemMedia, Electromagnetic) {
  const double f = 3e8;
  const Medium<C> vacuum = Medium<C>::electromagnetic(0, f, 1);
  const double c0 = 1 / std::sqrt(constants::vacuum_permittivity * constants::vacuum_permeability);
  EXPECT_NEAR(std::abs(vacuum.celerity() - C(c0)), 0, 1e-6);
  EXPECT_NEAR(vacuum.wavenumber().real(), 2 * test::pi * f / c0, 1e-12);
  EXPECT_NEAR(vacuum.impedance().real(), 376.730313, 1e-5);  // sqrt(mu_0 / epsilon_0)
  const Medium<C> glass = Medium<C>::electromagnetic(1, f, 2.25);
  EXPECT_NEAR(std::abs(glass.wavenumber() - 1.5 * vacuum.wavenumber()), 0, 1e-12);
  EXPECT_NEAR(std::abs(glass.impedance() - vacuum.impedance() / 1.5), 0, 1e-9);
  // A conductor: epsilon = epsilon_0 epsilon_r + i sigma / omega, so Im k > 0.
  const Medium<C> sea = Medium<C>::electromagnetic(2, 1e6, 81, 1, 4);
  EXPECT_NEAR(sea.permittivity().imag(), 4 / (2 * test::pi * 1e6), 1e-18);
  EXPECT_GT(sea.wavenumber().imag(), 0);
  EXPECT_EQ(sea.conductivity(), 4);
  EXPECT_NEAR(std::abs(sea.permeability() - C(constants::vacuum_permeability)), 0, 1e-20);
  // Real coefficients: no conductivity, and mu epsilon > 0.
  EXPECT_NO_THROW(Medium<double>::electromagnetic(3, f, 4));
  EXPECT_THROW(Medium<double>::electromagnetic(3, f, 4, 1, 1), std::invalid_argument);
  EXPECT_THROW(Medium<double>::electromagnetic(3, f, -4), std::invalid_argument);
  EXPECT_THROW(Medium<C>::electromagnetic(3, 0, 1), std::invalid_argument);
  EXPECT_THROW(Medium<C>::electromagnetic(3, f, 1, 1, -1), std::invalid_argument);
  EXPECT_THROW(vacuum.density(), std::invalid_argument);
}

TEST(BemMedia, OtherKinds) {
  const Medium<double> steel = Medium<double>::elastic(0, 0, 121e9, 81e9, 7850);
  EXPECT_EQ(steel.lame_lambda(), 121e9);
  EXPECT_EQ(steel.lame_mu(), 81e9);
  EXPECT_THROW(steel.pressure_wavenumber(), std::invalid_argument);  // elastostatics
  const Medium<double> wave = Medium<double>::elastic(0, 1000, 121e9, 81e9, 7850);
  EXPECT_NEAR(wave.pressure_wavenumber(), 2 * test::pi * 1000 * std::sqrt(7850 / (121e9 + 2 * 81e9)), 1e-12);
  EXPECT_NEAR(wave.shear_wavenumber(), 2 * test::pi * 1000 * std::sqrt(7850 / 81e9), 1e-12);
  EXPECT_THROW(Medium<double>::elastic(0, 0, 1, 0, 1), std::invalid_argument);
  EXPECT_EQ(Medium<double>::viscous(1, 1e-3).viscosity(), 1e-3);
  EXPECT_THROW(Medium<double>::viscous(1, 0), std::invalid_argument);
  EXPECT_EQ(Medium<double>::screened(2, 5).screening(), 5);
  for (const Medium<C>& m : {Medium<C>::rigid(1), Medium<C>::soft(2), Medium<C>::perfect_conductor(3)}) {
    EXPECT_FALSE(m.has_field());
    EXPECT_THROW(m.wavenumber(), std::invalid_argument);
  }
  EXPECT_TRUE(Medium<C>::other(4).has_field());
  EXPECT_STREQ(name(MediumKind::perfect_conductor), "perfect_conductor");
}

TEST(BemMedia, Model) {
  const Mesh<double, 2, 3> a = test::sphere<double>(0, 1), b = test::sphere<double>(0, 1, 2.0);
  const Medium<C> water = Medium<C>::acoustic(0, 100, 1500, 1000);
  const BemModel<double, 3> model({water, Medium<C>::rigid(1), Medium<C>::acoustic(2, 100, 340, 1.2)},
                                  {{&a, 1, 0}, {&b, 0, 2}});
  EXPECT_EQ(model.num_interfaces(), 2);
  EXPECT_EQ(model.medium(2).density(), C(1.2));
  EXPECT_EQ(model.interface(1).outside, 2);
  EXPECT_EQ(model.find(b), 1);
  const Mesh<double, 2, 3> c = test::sphere<double>(0, 1);
  EXPECT_EQ(model.find(c), -1);
  EXPECT_THROW(model.medium(7), std::invalid_argument);
  EXPECT_THROW(model.interface(2), std::invalid_argument);
  using Model = BemModel<double, 3>;
  // Two media with one id, different frequencies, unknown ids, a missing mesh, a mesh twice, no field on either side.
  EXPECT_THROW(Model({water, Medium<C>::soft(0)}, {}), std::invalid_argument);
  EXPECT_THROW(Model({water, Medium<C>::acoustic(1, 200, 340, 1.2)}, {}), std::invalid_argument);
  EXPECT_THROW(Model({water}, {{&a, 0, 5}}), std::invalid_argument);
  EXPECT_THROW(Model({water}, {{nullptr, 0, 0}}), std::invalid_argument);
  EXPECT_THROW(Model({water, Medium<C>::soft(1)}, {{&a, 1, 0}, {&a, 0, 1}}), std::invalid_argument);
  EXPECT_THROW(Model({Medium<C>::soft(0), Medium<C>::rigid(1)}, {{&a, 0, 1}}), std::invalid_argument);
  // An open interface, and the same medium on both sides of it, are valid.
  const Mesh<double, 2, 3> plate = test::unit_square<double>(2);
  EXPECT_NO_THROW(Model({water}, {{&plate, 0, 0}}));
}

/// A medium of the user: an id, has_field, and the wavenumber that the Helmholtz family reads.
struct Dispersive {
  int number = 0;
  C k = 1;
  int id() const { return number; }
  bool has_field() const { return true; }
  C wavenumber() const { return k; }
};

TEST(BemMedia, MediumOfTheUser) {
  const Mesh<double, 2, 3> a = test::sphere<double>(0, 1);
  using UserModel = BemModel<double, 3, Dispersive>;
  const UserModel model({{0, C(2, 0.1)}, {1, C(3, 0)}}, {{&a, 1, 0}});
  EXPECT_EQ(model.medium(0).wavenumber(), C(2, 0.1));
  EXPECT_THROW(UserModel({{0, 1}, {0, 2}}, {}), std::invalid_argument);
}

}  // namespace
}  // namespace fe
