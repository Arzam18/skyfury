// Skyfury, a self-taught NNUE chess engine.
// Copyright (C) 2026 Artanis
//
// This program is free software: you can redistribute it and/or modify it under the terms of the GNU General
// Public License as published by the Free Software Foundation, either version 3 of the License, or (at your
// option) any later version.
//
// This program is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the
// implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License
// for more details.
//
// You should have received a copy of the GNU General Public License along with this program. If not, see
// <https://www.gnu.org/licenses/>.

#pragma once

#include <cstddef>
#include <cstdint>

#ifdef SKYFURY_HAS_EMBEDDED_NET
extern "C" {
extern const uint8_t skyfury_embedded_net_start[];
extern const uint8_t skyfury_embedded_net_end[];
}

namespace skyfury {

inline const uint8_t* embedded_net_data() {
    return skyfury_embedded_net_start;
}

inline size_t embedded_net_size() {
    return static_cast<size_t>(skyfury_embedded_net_end - skyfury_embedded_net_start);
}

} // namespace skyfury
#endif
