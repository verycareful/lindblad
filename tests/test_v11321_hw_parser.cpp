// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.

// 1.1.32.1 - how hw_info.cpp reads Linux's lists and sizes.
//
// The parsers are private to src/hw_info.cpp, so this file compiles that source
// into itself, with its two outward names changed: the library's own copy is
// linked into the same program. No header that includes hw_info.hpp may come
// before the renaming.

#include <gtest/gtest.h>

#include <cstddef>
#include <string>
#include <utility>
#include <vector>

#if defined(__linux__)
#ifdef _OPENMP
#include <omp.h>
#endif
#include <sched.h>
#include <unistd.h>

#define hw v11321_hw
#define team_processors v11321_team_processors
#include "../src/hw_info.cpp"

using namespace lindblad;

namespace {

struct Reading {
    bool ok = false;
    std::vector<std::size_t> processors;
};

Reading parsed(const std::string& text) {
    Reading r;
    r.processors = {99};  // what an earlier list left behind
    r.ok = hw::parse_cpu_list(text, r.processors);
    return r;
}

}  // namespace

TEST(V11321HwParser, AListOfProcessorsIsReadWhole) {
    const std::vector<std::pair<std::string, std::vector<std::size_t>>> lists = {
        {"0", {0}},
        {"7\n", {7}},
        {"0-3", {0, 1, 2, 3}},
        {"2-2", {2}},
        {"0-1,4,6-7", {0, 1, 4, 6, 7}},
        {"0-1,4,6-7 \r\n", {0, 1, 4, 6, 7}},
        {"6-7,0", {0, 6, 7}},
        {std::to_string(hw::kMaxCpuNumber - 1), {hw::kMaxCpuNumber - 1}},
    };
    for (const auto& [text, want] : lists) {
        const Reading got = parsed(text);
        EXPECT_TRUE(got.ok) << "[" << text << "]";
        EXPECT_EQ(got.processors, want) << "[" << text << "]";
    }
}

TEST(V11321HwParser, WhatIsNoListIsRefused) {
    for (const std::string text :
         {"", "\n", "-", "-3", "3-", "3-1", "a", "0-a", "1,,2", ",1", "1,", "1 2", "+1", "0x1",
          "1.5", "1,1", "0-3,2-5", "0-4294967295", "18446744073709551616",
          "0-18446744073709551616"})
        EXPECT_FALSE(parsed(text).ok) << "[" << text << "]";
    EXPECT_FALSE(parsed(std::to_string(hw::kMaxCpuNumber)).ok);
}

TEST(V11321HwParser, ACacheSizeIsReadInItsUnit) {
    const std::vector<std::pair<std::string, std::size_t>> sizes = {
        {"512", 512},          {"512\n", 512},
        {"48K", 48u << 10},    {"48k", 48u << 10},
        {"96M", 96u << 20},    {"96m", 96u << 20},
        {"3G", std::size_t{3} << 30}, {"3g", std::size_t{3} << 30},
        {"", 0},  {"K", 0},  {"0", 0},  {"0K", 0},  {"5T", 0},
    };
    for (const auto& [text, want] : sizes)
        EXPECT_EQ(hw::parse_sysfs_size(text), want) << "[" << text << "]";
}

TEST(V11321HwParser, CoresOfTwoWidthsHaveNoWidth) {
    EXPECT_EQ(hw::uniform_width({}), 0u);
    EXPECT_EQ(hw::uniform_width({{0}, {1}, {2}}), 1u);
    EXPECT_EQ(hw::uniform_width({{0, 4}, {1, 5}}), 2u);
    EXPECT_EQ(hw::uniform_width({{0, 4}, {1, 5}, {2}}), 0u) << "a hybrid part";
}

TEST(V11321HwParser, OnlyAWholePartitionIsATopology) {
    const auto cpus = hw::online_cpu_dirs();
    if (cpus.empty()) GTEST_SKIP() << "the kernel lists no processors here";
    std::string all;
    for (const auto& [id, dir] : cpus) all += (all.empty() ? "" : ",") + std::to_string(id);
    const auto own = [](const std::string& dir) { return dir.substr(dir.rfind("cpu") + 3); };

    // Each processor alone, and all of them together.
    EXPECT_EQ(hw::linux_processor_groups([&](const std::string& dir, std::string& text) {
                  text = own(dir);
                  return true;
              }).size(),
              cpus.size());
    EXPECT_EQ(hw::linux_processor_groups([&](const std::string&, std::string& text) {
                  text = all;
                  return true;
              }).size(),
              1u);

    // One processor that names no list, a list of no form, a processor nobody
    // has, or a list without itself, makes the whole answer empty.
    const std::string last = std::to_string(cpus.back().first);
    const std::string beyond = std::to_string(cpus.back().first + 1);
    for (const std::string& odd :
         {std::string("unread"), std::string("x"), last + "," + beyond, beyond}) {
        EXPECT_TRUE(hw::linux_processor_groups([&](const std::string& dir, std::string& text) {
                        text = own(dir);
                        if (text != last) return true;
                        text = odd;
                        return odd != "unread";
                    }).empty())
            << odd;
    }
    if (cpus.size() < 2) return;
    // Two processors that each name the other alone: a partition, and nobody's.
    const std::string first = std::to_string(cpus.front().first);
    EXPECT_TRUE(hw::linux_processor_groups([&](const std::string& dir, std::string& text) {
                    text = own(dir);
                    text = text == last ? first : text == first ? last : text;
                    return true;
                }).empty());
    // The last processor claims the first, which claims itself alone.
    EXPECT_TRUE(hw::linux_processor_groups([&](const std::string& dir, std::string& text) {
                    text = own(dir);
                    if (text == last) text = first + "," + last;
                    return true;
                }).empty());
}

#else

TEST(V11321HwParser, ReadsLinuxOnly) {
    GTEST_SKIP() << "the lists and sizes are Linux's";
}

#endif
