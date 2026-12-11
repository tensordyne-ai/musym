// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Tensordyne, Inc.

#include "Pool.hpp"

#include <atomic>
#include <chrono>
#include <cstddef>
#include <latch>
#include <memory>
#include <optional>
#include <thread>

#include <catch2/catch_all.hpp>

namespace musym::test
{

namespace
{

using detail::Pool;

/// \brief Constructs objects containing their construction order, starting at 1.
class NumberedObjectFactory final
{
public:
    std::unique_ptr<std::size_t const> operator()() const { return std::make_unique<std::size_t const>(++mBuildCount); }

    std::size_t buildCount() const { return mBuildCount; }

private:
    mutable std::atomic<std::size_t> mBuildCount { 0 };
};

/// \brief Runs \p Body on a separate thread and joins it before returning.
template<typename BodyFn>
void runOnThreadAndJoin(BodyFn const& Body)
{
    std::jthread const Worker { Body };
}

}    // namespace

TEST_CASE("A pool reuses its first object for sequential leases", "[musym][pool]")
{
    Pool<std::size_t, 4> const  Objects;
    NumberedObjectFactory const Build;

    for (int i = 0; i < 3; ++i)
        CHECK(*Objects.lease(Build) == 1);
    CHECK(Build.buildCount() == 1);
}

TEST_CASE("A pool constructs and reuses a second object while the first is leased", "[musym][pool]")
{
    Pool<std::size_t, 4> const  Objects;
    NumberedObjectFactory const Build;
    std::size_t                 OtherObjectNumber = 0;

    {
        auto const FirstLease = Objects.lease(Build);
        runOnThreadAndJoin([&] { OtherObjectNumber = *Objects.lease(Build); });
        CHECK(*FirstLease == 1);
        CHECK(OtherObjectNumber == 2);

        // Reuse the second object while the first remains leased.
        runOnThreadAndJoin([&] { OtherObjectNumber = *Objects.lease(Build); });
        CHECK(OtherObjectNumber == 2);
    }
    CHECK(*Objects.lease(Build) == 1);
    CHECK(Build.buildCount() == 2);
}

TEST_CASE("A pool whose objects are all leased waits for its first object", "[musym][pool]")
{
    Pool<std::size_t, 2> const  Objects;
    NumberedObjectFactory const Build;
    std::latch                  SecondLeased { 1 };
    std::latch                  ThirdDone { 1 };
    std::size_t                 ThirdObjectNumber = 0;

    std::optional      FirstLease { Objects.lease(Build) };
    std::jthread const Second { [&]
                                {
                                    auto const Held = Objects.lease(Build);
                                    SecondLeased.count_down();
                                    ThirdDone.wait();
                                } };
    SecondLeased.wait();
    std::jthread Third { [&] { ThirdObjectNumber = *Objects.lease(Build); } };
    // Gives the third lease time to wait on the first object; it gets that object either way
    std::this_thread::sleep_for(std::chrono::milliseconds { 20 });
    FirstLease.reset();
    Third.join();
    ThirdDone.count_down();
    CHECK(ThirdObjectNumber == 1);
    CHECK(Build.buildCount() == 2);
}

}    // namespace musym::test
