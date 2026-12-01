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

#include <cstdint>
#include <cstring>
#include <cstdio>
#include <string>
#include <vector>
#include <unordered_map>
#include <fstream>
#include <stdexcept>
#include <zlib.h>

namespace skyfury {

struct NpyArray {
    std::string descr;          // e.g. "<f4", "<i2", "|u1"
    std::vector<size_t> shape;  // empty for scalar ()
    std::vector<uint8_t> data;

    size_t num_elements() const {
        size_t n = 1;
        for (size_t d : shape) n *= d;
        return n;
    }

    template <typename T>
    const T* as() const {
        return reinterpret_cast<const T*>(data.data());
    }
};

namespace npz {

inline uint16_t rd16(const uint8_t* p) {
    uint16_t v; std::memcpy(&v, p, 2); return v;
}
inline uint32_t rd32(const uint8_t* p) {
    uint32_t v; std::memcpy(&v, p, 4); return v;
}
inline void wr16(std::vector<uint8_t>& buf, uint16_t v) {
    uint8_t b[2]; std::memcpy(b, &v, 2);
    buf.insert(buf.end(), b, b + 2);
}
inline void wr32(std::vector<uint8_t>& buf, uint32_t v) {
    uint8_t b[4]; std::memcpy(b, &v, 4);
    buf.insert(buf.end(), b, b + 4);
}

inline NpyArray parse_npy_bytes(const uint8_t* bytes, size_t len) {
    if (len < 10 || std::memcmp(bytes, "\x93NUMPY", 6) != 0) {
        throw std::runtime_error("Invalid .npy header magic");
    }
    uint8_t major = bytes[6];
    size_t hdr_len = 0, hdr_off = 0;
    if (major == 1) {
        hdr_len = rd16(bytes + 8);
        hdr_off = 10;
    } else {
        if (len < 12) throw std::runtime_error("Truncated .npy header");
        hdr_len = rd32(bytes + 8);
        hdr_off = 12;
    }
    if (hdr_off + hdr_len > len) {
        throw std::runtime_error("Truncated .npy header");
    }
    std::string hdr(reinterpret_cast<const char*>(bytes + hdr_off), hdr_len);

    NpyArray arr;
    // Only C (row-major) order is supported: a Fortran-order array has the same shape but its values in a
    // different order, which would silently scramble the weights.
    size_t fpos = hdr.find("fortran_order");
    if (fpos != std::string::npos) {
        size_t colon = hdr.find(':', fpos);
        size_t val = (colon == std::string::npos) ? std::string::npos : hdr.find_first_not_of(' ', colon + 1);
        if (val != std::string::npos && hdr.compare(val, 4, "True") == 0)
            throw std::runtime_error("Fortran-order (column-major) arrays are not supported; save with C order");
    }
    // Parse 'descr'
    size_t dpos = hdr.find("'descr'");
    if (dpos == std::string::npos) dpos = hdr.find("\"descr\"");
    if (dpos != std::string::npos) {
        size_t q1 = hdr.find_first_of("'\"", dpos + 7);
        size_t q2 = hdr.find_first_of("'\"", q1 + 1);
        if (q1 != std::string::npos && q2 != std::string::npos)
            arr.descr = hdr.substr(q1 + 1, q2 - q1 - 1);
    }

    // Parse 'shape'
    size_t spos = hdr.find("'shape'");
    if (spos == std::string::npos) spos = hdr.find("\"shape\"");
    if (spos != std::string::npos) {
        size_t p1 = hdr.find('(', spos);
        size_t p2 = hdr.find(')', p1);
        if (p1 != std::string::npos && p2 != std::string::npos) {
            std::string inside = hdr.substr(p1 + 1, p2 - p1 - 1);
            size_t i = 0;
            while (i < inside.size()) {
                while (i < inside.size() && (inside[i] == ' ' || inside[i] == ',')) ++i;
                if (i >= inside.size()) break;
                size_t j = i;
                while (j < inside.size() && inside[j] >= '0' && inside[j] <= '9') ++j;
                if (j > i) {
                    arr.shape.push_back(std::stoull(inside.substr(i, j - i)));
                    i = j;
                } else {
                    ++i;
                }
            }
        }
    }

    size_t data_off = hdr_off + hdr_len;
    arr.data.assign(bytes + data_off, bytes + len);
    return arr;
}

// Read all arrays from a .npz archive in memory (supports both ZIP_STORED and ZIP_DEFLATED via Central Directory)
inline std::unordered_map<std::string, NpyArray> load_npz_from_memory(const uint8_t* data,
                                                                      size_t fsize,
                                                                      const std::string& label = "<memory>") {
    // Locate End of Central Directory (0x06054b50) from end of buffer
    if (!data || fsize < 22) throw std::runtime_error("Invalid .npz (too small): " + label);
    size_t eocd = std::string::npos;
    size_t min_off = (fsize > 65557) ? (fsize - 65557) : 0;
    for (size_t p = fsize - 22; ; --p) {
        if (rd32(data + p) == 0x06054b50U) {
            eocd = p;
            break;
        }
        if (p == min_off) break;
    }
    if (eocd == std::string::npos) {
        throw std::runtime_error("Cannot find ZIP EOCD in: " + label);
    }

    uint16_t num_entries = rd16(data + eocd + 10);
    uint32_t cd_offset   = rd32(data + eocd + 16);

    // Every offset and size below comes from the file, so each one is checked against the buffer before use:
    // a damaged or foreign file must produce an error message, never an out-of-bounds read.
    constexpr size_t MAX_ARRAY_BYTES = size_t(512) << 20;
    std::unordered_map<std::string, NpyArray> result;
    size_t pos = cd_offset;
    if (pos > fsize) throw std::runtime_error("Corrupt ZIP central directory in: " + label);
    for (uint16_t e = 0; e < num_entries; ++e) {
        if (pos + 46 > fsize || rd32(data + pos) != 0x02014b50U)
            throw std::runtime_error("Corrupt ZIP central directory in: " + label);
        uint16_t method    = rd16(data + pos + 10);
        uint32_t want_crc  = rd32(data + pos + 16);
        uint32_t comp_sz   = rd32(data + pos + 20);
        uint32_t uncomp_sz = rd32(data + pos + 24);
        uint16_t name_len  = rd16(data + pos + 28);
        uint16_t extra_len = rd16(data + pos + 30);
        uint16_t comm_len  = rd16(data + pos + 32);
        uint32_t lfh_off   = rd32(data + pos + 42);
        if (pos + 46 + size_t(name_len) > fsize)
            throw std::runtime_error("Corrupt ZIP entry name in: " + label);

        std::string fname(reinterpret_cast<const char*>(data + pos + 46), name_len);
        pos += 46 + size_t(name_len) + extra_len + comm_len;

        if (size_t(lfh_off) + 30 > fsize || rd32(data + lfh_off) != 0x04034b50U)
            throw std::runtime_error("Corrupt ZIP local header for " + fname + " in: " + label);
        uint16_t l_name  = rd16(data + lfh_off + 26);
        uint16_t l_extra = rd16(data + lfh_off + 28);
        size_t data_pos = size_t(lfh_off) + 30 + l_name + l_extra;
        if (data_pos > fsize || comp_sz > fsize - data_pos)
            throw std::runtime_error("Truncated ZIP entry " + fname + " in: " + label);
        if (uncomp_sz > MAX_ARRAY_BYTES)
            throw std::runtime_error("ZIP entry too large: " + fname + " in: " + label);
        if (method == 0 && uncomp_sz != comp_sz)
            throw std::runtime_error("Inconsistent sizes for stored entry " + fname + " in: " + label);

        std::string key = fname;
        if (key.size() > 4 && key.substr(key.size() - 4) == ".npy")
            key = key.substr(0, key.size() - 4);

        auto check_crc = [&](const uint8_t* p, size_t n) {
            uint32_t got = static_cast<uint32_t>(crc32(0L, p, static_cast<uInt>(n)));
            if (got != want_crc) throw std::runtime_error("CRC mismatch (damaged file) in " + fname + " of: " + label);
        };
        if (method == 0) {
            check_crc(data + data_pos, uncomp_sz);
            result[key] = parse_npy_bytes(data + data_pos, uncomp_sz);
        } else if (method == 8) {
            std::vector<uint8_t> raw(uncomp_sz);
            z_stream zs{};
            zs.next_in = const_cast<Bytef*>(data + data_pos);
            zs.avail_in = comp_sz;
            zs.next_out = raw.data();
            zs.avail_out = uncomp_sz;
            if (inflateInit2(&zs, -MAX_WBITS) != Z_OK)
                throw std::runtime_error("inflateInit2 failed");
            int ret = inflate(&zs, Z_FINISH);
            const uLong out_len = zs.total_out;
            inflateEnd(&zs);
            if (ret != Z_STREAM_END || out_len != uncomp_sz)
                throw std::runtime_error("Deflate decompression failed on " + fname);
            check_crc(raw.data(), uncomp_sz);
            result[key] = parse_npy_bytes(raw.data(), uncomp_sz);
        } else {
            throw std::runtime_error("Unsupported ZIP compression method in " + fname);
        }
    }
    return result;
}

// Read all arrays from a .npz archive on disk
inline std::unordered_map<std::string, NpyArray> load_npz(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) throw std::runtime_error("Cannot open .npz file: " + path);
    size_t fsize = static_cast<size_t>(ifs.tellg());
    ifs.seekg(0, std::ios::beg);
    std::vector<uint8_t> buf(fsize);
    if (fsize > 0 && !ifs.read(reinterpret_cast<char*>(buf.data()), fsize)) {
        throw std::runtime_error("Failed reading .npz file: " + path);
    }
    return load_npz_from_memory(buf.data(), buf.size(), path);
}

inline std::vector<uint8_t> build_npy_bytes(const std::string& descr,
                                            const std::vector<size_t>& shape,
                                            const void* raw_data,
                                            size_t byte_len) {
    std::string shape_str = "(";
    for (size_t i = 0; i < shape.size(); ++i) {
        shape_str += std::to_string(shape[i]);
        if (shape.size() == 1 || i + 1 < shape.size()) shape_str += ", ";
    }
    shape_str += ")";
    std::string dict = "{'descr': '" + descr + "', 'fortran_order': False, 'shape': " + shape_str + ", }";
    size_t total_hdr = 10 + dict.size() + 1; // +1 for trailing '\n'
    size_t pad = (64 - (total_hdr % 64)) % 64;
    dict.append(pad, ' ');
    dict.push_back('\n');

    std::vector<uint8_t> out;
    out.reserve(10 + dict.size() + byte_len);
    const uint8_t magic[8] = {0x93, 'N', 'U', 'M', 'P', 'Y', 1, 0};
    out.insert(out.end(), magic, magic + 8);
    wr16(out, static_cast<uint16_t>(dict.size()));
    out.insert(out.end(), dict.begin(), dict.end());
    const uint8_t* ptr = static_cast<const uint8_t*>(raw_data);
    out.insert(out.end(), ptr, ptr + byte_len);
    return out;
}

class NpzWriter {
    struct Entry {
        std::string fname;
        uint16_t method;
        uint32_t crc;
        uint32_t comp_sz;
        uint32_t uncomp_sz;
        uint32_t lfh_offset;
    };
    std::vector<uint8_t> archive;
    std::vector<Entry> entries;
    bool compress;

public:
    explicit NpzWriter(bool compress_deflate = true) : compress(compress_deflate) {}

    void add_raw(const std::string& name,
                 const std::string& descr,
                 const std::vector<size_t>& shape,
                 const void* data,
                 size_t byte_len) {
        std::vector<uint8_t> npy = build_npy_bytes(descr, shape, data, byte_len);
        uint32_t crc = crc32(0L, Z_NULL, 0);
        crc = crc32(crc, npy.data(), static_cast<uInt>(npy.size()));

        std::string fname = name + ".npy";
        uint16_t method = 0;
        std::vector<uint8_t> payload;

        if (compress) {
            z_stream zs{};
            if (deflateInit2(&zs, 4, Z_DEFLATED, -MAX_WBITS, 8, Z_DEFAULT_STRATEGY) == Z_OK) {
                payload.resize(deflateBound(&zs, static_cast<uLong>(npy.size())));
                zs.next_in = npy.data();
                zs.avail_in = static_cast<uInt>(npy.size());
                zs.next_out = payload.data();
                zs.avail_out = static_cast<uInt>(payload.size());
                if (deflate(&zs, Z_FINISH) == Z_STREAM_END) {
                    payload.resize(zs.total_out);
                    method = 8;
                }
                deflateEnd(&zs);
            }
        }
        if (method == 0) payload = std::move(npy);

        Entry e;
        e.fname = fname;
        e.method = method;
        e.crc = crc;
        e.comp_sz = static_cast<uint32_t>(payload.size());
        e.uncomp_sz = (method == 0) ? e.comp_sz : static_cast<uint32_t>(10 + byte_len + ((npy.empty()) ? 0 : 0));
        // Exact uncompressed size:
        // Note: if method == 8, npy is still intact!
        if (method == 8) e.uncomp_sz = static_cast<uint32_t>(npy.size());
        e.lfh_offset = static_cast<uint32_t>(archive.size());

        // Local file header
        wr32(archive, 0x04034b50U);
        wr16(archive, 20);      // version needed
        wr16(archive, 0);       // flags
        wr16(archive, method);
        wr16(archive, 0);       // mod time
        wr16(archive, 0);       // mod date
        wr32(archive, e.crc);
        wr32(archive, e.comp_sz);
        wr32(archive, e.uncomp_sz);
        wr16(archive, static_cast<uint16_t>(fname.size()));
        wr16(archive, 0);       // extra len
        archive.insert(archive.end(), fname.begin(), fname.end());
        archive.insert(archive.end(), payload.begin(), payload.end());

        entries.push_back(e);
    }

    void save(const std::string& path) {
        uint32_t cd_off = static_cast<uint32_t>(archive.size());
        for (const auto& e : entries) {
            wr32(archive, 0x02014b50U);
            wr16(archive, 20);
            wr16(archive, 20);
            wr16(archive, 0);
            wr16(archive, e.method);
            wr16(archive, 0);
            wr16(archive, 0);
            wr32(archive, e.crc);
            wr32(archive, e.comp_sz);
            wr32(archive, e.uncomp_sz);
            wr16(archive, static_cast<uint16_t>(e.fname.size()));
            wr16(archive, 0);
            wr16(archive, 0);
            wr16(archive, 0);
            wr16(archive, 0);
            wr32(archive, 0);
            wr32(archive, e.lfh_offset);
            archive.insert(archive.end(), e.fname.begin(), e.fname.end());
        }
        uint32_t cd_sz = static_cast<uint32_t>(archive.size()) - cd_off;

        // End of Central Directory
        wr32(archive, 0x06054b50U);
        wr16(archive, 0);
        wr16(archive, 0);
        wr16(archive, static_cast<uint16_t>(entries.size()));
        wr16(archive, static_cast<uint16_t>(entries.size()));
        wr32(archive, cd_sz);
        wr32(archive, cd_off);
        wr16(archive, 0);

        std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
        if (!ofs || !ofs.write(reinterpret_cast<const char*>(archive.data()), archive.size())) {
            throw std::runtime_error("Failed writing .npz file: " + path);
        }
    }
};

} // namespace npz

} // namespace skyfury
