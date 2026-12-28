#pragma once
#include "common/paths.hpp"
#include "core/graph.hpp"

#include <bit>
#include <cstring>
#include <unordered_map>
#include <zip.h>

// Decode IEEE 754 binary16 without compiler-specific half-precision runtime helpers.
inline float decodeFloat16(uint16_t bits) {
    const uint32_t sign = uint32_t(bits & 0x8000u) << 16;
    const uint32_t exponent = (bits >> 10) & 31u;
    const uint32_t fraction = bits & 1023u;
    if (exponent == 0) {
        const float magnitude = std::ldexp(float(fraction), -24);
        return sign ? -magnitude : magnitude;
    }
    const uint32_t value = exponent == 31
        ? sign | 0x7f800000u | (fraction << 13)
        : sign | ((exponent + 112u) << 23) | (fraction << 13);
    return std::bit_cast<float>(value);
}

// A data-only reader for ZIP checkpoints. GLOBAL, NEWOBJ and REDUCE are
// inert labels. No pickle callable, module, user hook or external command runs.
namespace checkpoint {
struct Node;
using P = shared_ptr<Node>;
struct Node {
    Str text;
    long long value = 0;
    vector<P> items;
    map<Str, P> fields;
    P get(const Str &key) {
        auto it = fields.find(key);
        return it == fields.end() ? nullptr : it->second;
    }
};
struct Reader {
    Str data;
    size_t pos = 0;
    vector<P> stack;
    std::unordered_map<unsigned, P> memo;
    P make(Str s = "", long long n = 0) {
        auto a = make_shared<Node>();
        a->text = s;
        a->value = n;
        return a;
    }
    P pop() {
        require(!stack.empty(), "pickle stack underflow");
        auto x = stack.back();
        stack.pop_back();
        return x;
    }
    Str take(size_t n) {
        require(n <= data.size() - pos, "truncated .pt");
        auto s = data.substr(pos, n);
        pos += n;
        return s;
    }
    unsigned num(int n) {
        unsigned t = 0;
        for (int i = 0; i < n; ++i)
            t |= unsigned((unsigned char)data.at(pos++)) << (i * 8);
        return t;
    }
    Str line() {
        auto end = data.find('\n', pos);
        require(end != Str::npos, "invalid GLOBAL");
        auto s = take(end - pos);
        pos++;
        return s;
    }
    vector<P> tuple(int count = -1) {
        size_t j = stack.size();
        if (count >= 0) {
            require(j >= size_t(count), "invalid tuple");
            j -= count;
        } else {
            while (j && stack[j - 1])
                j--;
            require(j > 0, "missing MARK");
        }
        vector<P> out(stack.begin() + j, stack.end());
        stack.resize(j - (count < 0));
        return out;
    }
    P parse() {
        while (pos < data.size()) {
            int op = num(1);
            P v;
            switch (op) {
            case 128:
                require(num(1) <= 5, "unsupported pt version");
                continue;
            case 149:
                take(8);
                continue;
            case '(':
                stack.push_back(nullptr);
                continue;
            case '.':
                return pop();
            case 'X':
                v = make(take(num(4)));
                break;
            case 140:
            case 'U':
                v = make(take(num(1)));
                break;
            case 'c': {
                Str module = line();
                v = make(module + "." + line());
                break;
            }
            case 147: {
                auto name = pop();
                v = make(pop()->text + "." + name->text);
                break;
            }
            case 'q':
            case 'r':
            case 148: {
                unsigned key = op == 148 ? memo.size() : num(op == 'q' ? 1 : 4);
                memo[key] = stack.at(stack.size() - 1);
                continue;
            }
            case 'h':
            case 'j':
                v = memo.at(num(op == 'h' ? 1 : 4));
                break;
            case 'K':
            case 'J':
            case 'M':
                v = make("", int(num(op == 'K' ? 1 : op == 'J' ? 4 : 2)));
                break;
            case 'G':
                take(8);
                v = make();
                break;
            case 138:
                take(num(1));
                v = make();
                break;
            case 136:
            case 137:
            case 'N':
            case '}':
            case ']':
            case ')':
            case 143:
                v = make();
                break;
            case 't':
            case 133:
            case 134:
            case 135:
                v = make();
                v->items = tuple(op == 't' ? -1 : op - 132);
                break;
            case 's':
            case 'u': {
                auto kv = tuple(op == 's' ? 2 : -1);
                auto root = pop();
                require(root && kv.size() % 2 == 0, "invalid dict");
                for (size_t i = 0; i < kv.size(); i += 2)
                    root->fields[kv.at(i)->text] = kv.at(i + 1);
                v = root;
                break;
            }
            case 'a':
            case 'e':
            case 144: {
                auto xs = tuple(op == 'a' ? 1 : -1);
                v = pop();
                v->items.insert(v->items.end(), xs.begin(), xs.end());
                break;
            }
            case 'R':
            case 129: {
                auto args = pop(), fn = pop();
                v = make(fn->text);
                v->items = args->items;
                if (fn->text.find("._rebuild_parameter") != Str::npos)
                    v = args->items.at(0);
                break;
            }
            case 'b': {
                auto state = pop();
                v = pop();
                v->fields = state->fields;
                break;
            }
            case 'Q':
                v = pop();
                break;
            default:
                throw runtime_error("unsupported .pt opcode " + to_string(op));
            }
            stack.push_back(v);
        }
        throw runtime_error("incomplete .pt");
    }
};
struct Archive {
    unique_ptr<zip_t, decltype(&zip_discard)> z{nullptr, zip_discard};
    Str base;
    map<Str, P> tensors;
    Str architecture;
    Str read(Str file) {
        zip_stat_t st{};
        require(zip_stat(z.get(), (base + file).c_str(), 0, &st) == 0 && st.size < (1ull << 30),
                "bad pt entry " + file);
        unique_ptr<zip_file_t, decltype(&zip_fclose)> f(zip_fopen(z.get(), (base + file).c_str(), 0),
                                                        zip_fclose);
        Str b(st.size, 0);
        require(f && zip_fread(f.get(), b.data(), b.size()) == int64_t(b.size()), "bad pt data");
        return b;
    }
    void walk(P p, Str prefix, int depth = 0) {
        require(depth < 80 && tensors.size() < 50000, "bad module tree");
        for (Str s : {"_parameters", "_buffers"})
            if (auto d = p->get(s))
                for (auto &[k, v] : d->fields)
                    if (v->text.find("._rebuild_tensor") != Str::npos)
                        tensors[prefix + k] = v;
        if (auto children = p->get("_modules"))
            for (auto &[k, v] : children->fields)
                walk(v, prefix + k + ".", depth + 1);
    }
    Archive(fs::path file) {
        z.reset(zip_open(paths::utf8(file).c_str(), ZIP_RDONLY, nullptr));
        require(bool(z), "cannot open .pt " + paths::utf8(file));
        for (int i = 0; i < zip_get_num_entries(z.get(), 0); i++) {
            Str s = zip_get_name(z.get(), i, 0);
            if (s.ends_with("data.pkl")) {
                base = s.substr(0, s.size() - 8);
                break;
            }
        }
        auto root = Reader{read("data.pkl")}.parse();
        for (Str name : {"ema", "model", "state_dict", ""}) {
            auto model = name.empty() ? root : root->get(name);
            if (!model)
                continue;
            if (auto y = model->get("yaml"))
                if (auto id = y->get("yaml_file"))
                    architecture = paths::utf8(paths::fromUtf8(id->text).stem());
            if (architecture.empty())
                if (auto id = model->get("yaml_file"))
                    architecture = paths::utf8(paths::fromUtf8(id->text).stem());
            if (architecture.ends_with("-depth-log"))
                architecture.resize(architecture.size() - 4);
            walk(model, "");
            for (auto &[k, v] : model->fields)
                if (v->text.find("._rebuild_tensor") != Str::npos)
                    tensors[k] = v;
            if (!tensors.empty())
                break;
        }
        require(!tensors.empty(), "no tensor data in pt");
    }
    void load(Graph &g, bool transfer) {
        size_t loaded = 0, skip = 0;
        vector<Str> bad;
        for (auto &[name, p] : g.params) {
            auto it = tensors.find(name);
            if (it == tensors.end()) {
                bad.push_back(name + " missing");
                continue;
            }
            auto &a = it->second->items;
            auto &st = a.at(0)->items;
            Str type = st.at(1)->text, key = st.at(2)->text;
            auto &dims = a.at(2)->items;
            vector<int> shape;
            for (auto &n : dims)
                shape.push_back(n->value);
            if (shape != p.dims) {
                if (transfer && (name.find(".linear.") != Str::npos || name.find("cv3.") != Str::npos ||
                                 name.find("classifier.") != Str::npos || name.find("semseg.") != Str::npos ||
                                 name.find("aux_head.") != Str::npos)) {
                    skip++;
                    continue;
                }
                bad.push_back(name + " shape mismatch");
                continue;
            }
            auto buf = read("data/" + key);
            size_t off = a.at(1)->value;
            int z = p.t.size();
            V out(z);
            bool fp32 = type == "torch.FloatStorage", fp16 = type == "torch.HalfStorage";
            require(fp32 || fp16 || type == "torch.BFloat16Storage", "unsupported storage " + type);
            size_t cap = buf.size() / (fp32 ? 4 : 2);
            require(off <= cap && cap - off >= size_t(z), "bad tensor bounds");
            size_t stride = 1;
            for (int j = int(shape.size()) - 1; j >= 0; j--) {
                require(shape[j] == 1 || a.at(3)->items.at(j)->value == int64_t(stride),
                        "non-contiguous tensor " + name);
                stride *= shape[j];
            }
            if (fp32)
                std::memcpy(out.data(), buf.data() + 4 * off, z * 4);
            else
                for (int i = 0; i < z; i++) {
                    uint16_t h;
                    std::memcpy(&h, buf.data() + 2 * (off + i), 2);
                    out[i] = fp16 ? decodeFloat16(h) : std::bit_cast<float>(unsigned(h) << 16);
                }
            writegpu(p.t.x, out);
            loaded++;
        }
        cout << "pt: " << loaded << "/" << g.params.size() << " tensors, " << skip
             << " reinitialized for dataset classes" << endl;
        if (!bad.empty()) {
            for (int i = 0; i < min(10, int(bad.size())); i++)
                cerr << bad[i] << endl;
            throw runtime_error(to_string(bad.size()) + " incompatible tensors");
        }
    }
};
} // namespace checkpoint
