// Direct CPU comparison for waltwildwest/wind-splat 210b182 (C++17).
// Compile this single TU with upstream/include and upstream/src on the
// include path, linking Zstd. Do not link another copy of the codec.
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <utility>

// WindSplat v0.6 only exposes a file-path reader, including between stages.
// Resolve its unqualified ifstream in windsplat:: to this read-only view:
// the constructor argument is the borrowed file contents, not a path.
// No disk access, whole-stream copy at open, or changes to the codec source.
namespace windsplat {
class ifstream : public std::istream {
    struct Buffer : std::streambuf {
        explicit Buffer(const std::string& data) {
            auto start = const_cast<char*>(data.data());
            setg(start, start + data.size(), start + data.size()); // ios::ate
        }
        pos_type seekpos(pos_type p, std::ios_base::openmode) override {
            const auto off = off_type(p);
            if (off < 0 || off > egptr() - eback()) return pos_type(-1);
            setg(eback(), eback() + off, egptr());
            return p;
        }
        pos_type seekoff(off_type off, std::ios_base::seekdir dir, std::ios_base::openmode m) override {
            auto base = dir == std::ios::beg ? eback() : dir == std::ios::cur ? gptr() : egptr();
            return seekpos(off + (base - eback()), m);
        }
    } buffer;
public:
    ifstream(const std::string& data, std::ios_base::openmode) : std::istream(nullptr), buffer(data) {
        rdbuf(&buffer);
    }
};
}
#include "codec.cpp"

namespace {
namespace w = windsplat;
using Drawings = std::vector<w::Drawing>;
using Order = std::vector<unsigned>;
using Packets = std::vector<w::Bytes>;
using Clock = std::chrono::steady_clock;

void require(bool ok, const char* reason) {
    if (!ok) throw std::runtime_error(reason);
}

std::string encode_wind(const w::Options& opts, unsigned version, Drawings& source) {
    std::ostringstream first;
    w::encode(first, opts, unsigned(source.size()), [&](unsigned i) { return std::move(source.at(i)); });
    auto data = std::move(first).str();
    w::TrackOptions track;
    track.level = opts.level;
    w::TreeOptions tree;
    tree.level = opts.level;
    for (unsigned stage = 4; stage <= version; ++stage) {
        std::ostringstream next;
        if (stage == 4) w::track(next, data, track);
        if (stage == 5) w::tree(next, data, tree);
        if (stage == 6) w::accelerate(next, data, tree);
        data = std::move(next).str();
    }
    return data;
}

void verify(const std::string& data, const Drawings& input, const w::Options& opts,
            unsigned version, const Order& order) {
    w::Decoder d(data);
    const auto& o = d.options();
    require(d.version() == version && d.index().size() == input.size() &&
            o.stride == opts.stride && o.fps_num == opts.fps_num && o.fps_den == opts.fps_den &&
            o.width == opts.width && o.height == opts.height && o.group == opts.group, "Header mismatch");
    for (auto i : order) {
        const auto& a = d.index()[i];
        const auto& b = input[i];
        require(a.frame == b.frame && a.hold == b.hold && (!b.cut || a.key == i) &&
                !std::memcmp(a.lens.data(), b.lens.data(), 16), "Metadata mismatch");
        require(d.decode(i) == b.records, "Record mismatch");
    }
}

// Independent raw Zstandard frames, one per drawing. Exclude directory,
// timing metadata and application checksums from both bytes and timings.
Packets encode_plain(const Drawings& source, int level) {
    std::unique_ptr<ZSTD_CCtx, decltype(&ZSTD_freeCCtx)> c(ZSTD_createCCtx(), ZSTD_freeCCtx);
    require(bool(c), "Zstd encoder allocation");
    Packets frames;
    frames.reserve(source.size());
    for (const auto& drawing : source) {
        const auto& r = drawing.records;
        auto& frame = frames.emplace_back(ZSTD_compressBound(r.size()));
        auto n = ZSTD_compressCCtx(c.get(), frame.data(), frame.size(), r.data(), r.size(), level);
        require(!ZSTD_isError(n), ZSTD_getErrorName(n));
        frame.resize(n);
    }
    return frames;
}

void decode_plain(const Packets& frames, const Order& order, const Drawings* expected = nullptr) {
    std::unique_ptr<ZSTD_DCtx, decltype(&ZSTD_freeDCtx)> c(ZSTD_createDCtx(), ZSTD_freeDCtx);
    require(bool(c), "Zstd decoder allocation");
    w::Bytes output;
    for (auto i : order) {
        const auto& f = frames[i];
        auto size = ZSTD_getFrameContentSize(f.data(), f.size());
        require(size <= 32u * 1024 * 1024, "Invalid frame size");
        output.resize(size);
        auto n = ZSTD_decompressDCtx(c.get(), output.data(), size, f.data(), f.size());
        require(n == size, "Zstd decode error");
        if (expected) require(output == (*expected)[i].records, "Zstd record mismatch");
    }
}

template<class F>
double measure(unsigned passes, F run) {
    std::vector<double> times;
    for (unsigned k = 0; k < passes; ++k) {
        const auto start = run();
        auto elapsed = Clock::now() - start;
        times.push_back(std::chrono::duration<double, std::milli>(elapsed).count());
    }
    std::sort(times.begin(), times.end());
    return (times[(passes - 1) / 2] + times[passes / 2]) * 0.5;
}
} // namespace

int main(int argc, char** argv) try {
    if (argc != 3) throw std::runtime_error("Usage: wind INPUT.wsp PASSES");
    int passes = std::stoi(argv[2]);
    require(passes > 0, "Expected positive pass count");
    std::ifstream in(argv[1], std::ios::binary);
    require(in.good(), "Cannot open input");
    std::string original((std::istreambuf_iterator<char>(in)), {});
    w::Decoder reader(original);
    auto options = reader.options();
    unsigned version = reader.version();
    options.motion = options.lattice;
    options.level = version == 2 ? 16 : 9;

    Drawings input(reader.index().size());
    size_t raw = 0;
    for (unsigned i = 0; i < input.size(); ++i) {
        const auto& e = reader.index()[i];
        auto& d = input[i];
        static_cast<w::Timing&>(d) = e;
        d.cut = e.key == i;
        d.records = reader.decode(i);
        raw += d.records.size();
    }
    Order seq(input.size());
    std::iota(seq.begin(), seq.end(), 0);
    Order shuffled = seq;
    uint32_t seed = 0x1551cafe;
    for (auto i = seq.size() - 1; i > 0; --i) {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        std::swap(shuffled[i], shuffled[seed % (i + 1)]);
    }

    auto report = [&](const std::string& name, size_t bytes, double enc, auto decode) {
        double sequential = decode(seq);
        double random = decode(shuffled);
        std::cout << std::fixed << std::setprecision(6) << "codec=" << name
                  << " bytes=" << bytes << " raw=" << raw << " frames=" << input.size()
                  << " encode_ms=" << enc << " sequential_ms=" << sequential
                  << " shuffled_ms=" << random;
    };

    std::string stream;
    auto enc = measure(passes, [&] {
        Drawings owned = input; // exclude input copy, as in splatreel compare
        auto start = Clock::now();
        stream = encode_wind(options, version, owned);
        return start;
    });
    verify(stream, input, options, version, shuffled);
    report("wind", stream.size(), enc, [&](const Order& order) {
        return measure(passes, [&] {
            auto start = Clock::now();
            w::Decoder d(stream);
            for (auto i : order) d.decode(i);
            return start;
        });
    });
    std::cout << " identical_stream=" << std::boolalpha << (stream == original) << std::endl;

    for (int level : {3, 9}) {
        Packets frames;
        enc = measure(passes, [&] {
            auto start = Clock::now();
            frames = encode_plain(input, level);
            return start;
        });
        decode_plain(frames, shuffled, &input);
        size_t total = 0;
        for (const auto& f : frames) total += f.size();
        report("zstd" + std::to_string(level), total, enc, [&](const Order& order) {
            return measure(passes, [&] {
                auto start = Clock::now();
                decode_plain(frames, order);
                return start;
            });
        });
        std::cout << std::endl;
    }
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
