/*
 * Skyfury, a self-taught NNUE chess engine.
 * Copyright (C) 2026 Artanis
 *
 * This program is free software: you can redistribute it and/or modify it under the terms of the GNU General
 * Public License as published by the Free Software Foundation, either version 3 of the License, or (at your
 * option) any later version.
 *
 * This program is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the
 * implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License
 * for more details.
 *
 * You should have received a copy of the GNU General Public License along with this program. If not, see
 * <https://www.gnu.org/licenses/>.
 */

#ifdef SKYFURY_EMBED_NET_FILE
#if defined(__APPLE__)
    .const_data
    .align 4
    .globl _skyfury_embedded_net_start
    .globl _skyfury_embedded_net_end
_skyfury_embedded_net_start:
    .incbin SKYFURY_EMBED_NET_FILE
_skyfury_embedded_net_end:
#elif defined(_WIN32)
    .section .rdata,"dr"
    .balign 16
    .globl skyfury_embedded_net_start
    .globl skyfury_embedded_net_end
skyfury_embedded_net_start:
    .incbin SKYFURY_EMBED_NET_FILE
skyfury_embedded_net_end:
#else
    .section .rodata
    .balign 16
    .globl skyfury_embedded_net_start
    .globl skyfury_embedded_net_end
skyfury_embedded_net_start:
    .incbin SKYFURY_EMBED_NET_FILE
skyfury_embedded_net_end:
    .section .note.GNU-stack,"",@progbits
#endif
#endif
