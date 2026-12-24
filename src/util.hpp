#pragma once

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <string_view>
#include <vector>

namespace bh {

enum class Mode {
    Wifi,
    Surf,
    SurfPin,
};

struct ColorRGBA {
    float r = 0.86f;
    float g = 0.86f;
    float b = 0.87f;
    float a = 1.0f;
};

inline double nowSec() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

template <typename T>
inline T clampVal(T v, T lo, T hi) {
    return std::max(lo, std::min(hi, v));
}

inline std::string trim(std::string_view sv) {
    size_t a = 0;
    size_t b = sv.size();
    while (a < b && std::isspace(static_cast<unsigned char>(sv[a]))) a++;
    while (b > a && std::isspace(static_cast<unsigned char>(sv[b - 1]))) b--;
    return std::string(sv.substr(a, b - a));
}

inline std::string toLower(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

inline std::string normalizeHexAddr(std::string s) {
    s = toLower(trim(s));
    if (s.rfind("0x", 0) == 0) s.erase(0, 2);
    size_t nz = s.find_first_not_of('0');
    if (nz == std::string::npos) return s.empty() ? "" : "0";
    return s.substr(nz);
}

inline std::string jsonEscape(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default: out.push_back(c); break;
        }
    }
    return out;
}

inline std::string homeDir() {
    const char* h = std::getenv("HOME");
    return (h && h[0]) ? std::string(h) : "/tmp";
}

// -----------------------------------------------------------------------------
// Minimal JSON parser helpers (handles objects, arrays, strings, numbers, bools)
// -----------------------------------------------------------------------------
namespace mini_json {

inline void skipWs(const std::string& s, size_t& i) {
    while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n')) i++;
}

inline bool parseString(const std::string& s, size_t& i, std::string& out) {
    skipWs(s, i);
    if (i >= s.size() || s[i] != '"') return false;
    i++;
    out.clear();
    while (i < s.size()) {
        char c = s[i++];
        if (c == '"') return true;
        if (c == '\\' && i < s.size()) {
            char e = s[i++];
            switch (e) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u': {
                    if (i + 4 <= s.size()) {
                        unsigned cp = 0;
                        for (int k = 0; k < 4; k++) {
                            char h = s[i + k];
                            cp <<= 4;
                            if (h >= '0' && h <= '9') cp |= (h - '0');
                            else if (h >= 'a' && h <= 'f') cp |= (10 + h - 'a');
                            else if (h >= 'A' && h <= 'F') cp |= (10 + h - 'A');
                        }
                        i += 4;
                        if (cp < 0x80) {
                            out.push_back(static_cast<char>(cp));
                        } else if (cp < 0x800) {
                            out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
                            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                        } else {
                            out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
                            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
                            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                        }
                    }
                    break;
                }
                default: out.push_back(e); break;
            }
        } else {
            out.push_back(c);
        }
    }
    return false;
}

inline size_t findMatchingEnd(const std::string& s, size_t start) {
    if (start >= s.size()) return std::string::npos;
    char open = s[start];
    char close = (open == '{') ? '}' : (open == '[' ? ']' : '\0');
    if (!close) return std::string::npos;
    int depth = 0;
    bool inStr = false;
    for (size_t i = start; i < s.size(); i++) {
        char c = s[i];
        if (inStr) {
            if (c == '\\') { i++; continue; }
            if (c == '"') inStr = false;
            continue;
        }
        if (c == '"') { inStr = true; continue; }
        if (c == open) depth++;
        else if (c == close) {
            depth--;
            if (depth == 0) return i;
        }
    }
    return std::string::npos;
}

inline bool findValueSpan(const std::string& obj, std::string_view key, size_t& valStart, size_t& valEnd) {
    size_t i = 0;
    skipWs(obj, i);
    if (i >= obj.size() || obj[i] != '{') return false;
    i++;
    while (i < obj.size()) {
        skipWs(obj, i);
        if (i >= obj.size() || obj[i] == '}') return false;
        std::string k;
        if (!parseString(obj, i, k)) return false;
        skipWs(obj, i);
        if (i >= obj.size() || obj[i] != ':') return false;
        i++;
        skipWs(obj, i);
        size_t vs = i;
        size_t ve = i;
        if (i >= obj.size()) return false;
        if (obj[i] == '"') {
            std::string tmp;
            if (!parseString(obj, i, tmp)) return false;
            ve = i;
        } else if (obj[i] == '{' || obj[i] == '[') {
            size_t closePos = findMatchingEnd(obj, i);
            if (closePos == std::string::npos) return false;
            ve = closePos + 1;
            i = ve;
        } else {
            while (i < obj.size() && obj[i] != ',' && obj[i] != '}' && obj[i] != ']') i++;
            ve = i;
        }
        if (k == key) {
            valStart = vs;
            valEnd = ve;
            return true;
        }
        skipWs(obj, i);
        if (i < obj.size() && obj[i] == ',') i++;
    }
    return false;
}

inline bool getString(const std::string& obj, std::string_view key, std::string& out) {
    size_t a = 0, b = 0;
    if (!findValueSpan(obj, key, a, b)) return false;
    size_t p = a;
    return parseString(obj, p, out);
}

inline bool getDouble(const std::string& obj, std::string_view key, double& out) {
    size_t a = 0, b = 0;
    if (!findValueSpan(obj, key, a, b)) return false;
    std::string tok = trim(std::string_view(obj).substr(a, b - a));
    if (tok.empty()) return false;
    char* endp = nullptr;
    double v = std::strtod(tok.c_str(), &endp);
    if (endp == tok.c_str()) return false;
    out = v;
    return true;
}

inline bool getInt(const std::string& obj, std::string_view key, int& out) {
    double d = 0.0;
    if (!getDouble(obj, key, d)) return false;
    out = static_cast<int>(std::llround(d));
    return true;
}

inline bool getBool(const std::string& obj, std::string_view key, bool& out) {
    size_t a = 0, b = 0;
    if (!findValueSpan(obj, key, a, b)) return false;
    std::string tok = trim(std::string_view(obj).substr(a, b - a));
    if (tok == "true") { out = true; return true; }
    if (tok == "false") { out = false; return true; }
    return false;
}

inline bool getObject(const std::string& obj, std::string_view key, std::string& out) {
    size_t a = 0, b = 0;
    if (!findValueSpan(obj, key, a, b)) return false;
    if (obj[a] != '{') return false;
    out = obj.substr(a, b - a);
    return true;
}

inline bool getIntPair(const std::string& obj, std::string_view key, int& x, int& y) {
    size_t a = 0, b = 0;
    if (!findValueSpan(obj, key, a, b)) return false;
    if (obj[a] != '[') return false;
    size_t comma = obj.find(',', a + 1);
    if (comma == std::string::npos || comma >= b) return false;
    std::string sx = trim(std::string_view(obj).substr(a + 1, comma - (a + 1)));
    std::string sy = trim(std::string_view(obj).substr(comma + 1, b - 1 - (comma + 1)));
    x = static_cast<int>(std::llround(std::strtod(sx.c_str(), nullptr)));
    y = static_cast<int>(std::llround(std::strtod(sy.c_str(), nullptr)));
    return true;
}

inline std::vector<std::string> splitTopObjects(const std::string& arr) {
    std::vector<std::string> out;
    size_t i = 0;
    skipWs(arr, i);
    if (i >= arr.size() || arr[i] != '[') return out;
    i++;
    while (i < arr.size()) {
        skipWs(arr, i);
        if (i >= arr.size() || arr[i] == ']') break;
        if (arr[i] == '{') {
            size_t end = findMatchingEnd(arr, i);
            if (end == std::string::npos) break;
            out.push_back(arr.substr(i, end - i + 1));
            i = end + 1;
        } else {
            i++;
        }
        skipWs(arr, i);
        if (i < arr.size() && arr[i] == ',') i++;
    }
    return out;
}

template <typename Fn>
inline void forEachObjectMember(const std::string& obj, Fn&& fn) {
    size_t i = 0;
    skipWs(obj, i);
    if (i >= obj.size() || obj[i] != '{') return;
    i++;
    while (i < obj.size()) {
        skipWs(obj, i);
        if (i >= obj.size() || obj[i] == '}') return;
        std::string k;
        if (!parseString(obj, i, k)) return;
        skipWs(obj, i);
        if (i >= obj.size() || obj[i] != ':') return;
        i++;
        skipWs(obj, i);
        if (i >= obj.size()) return;
        if (obj[i] == '{') {
            size_t end = findMatchingEnd(obj, i);
            if (end == std::string::npos) return;
            fn(k, obj.substr(i, end - i + 1));
            i = end + 1;
        } else if (obj[i] == '[') {
            size_t end = findMatchingEnd(obj, i);
            if (end == std::string::npos) return;
            i = end + 1;
        } else if (obj[i] == '"') {
            std::string tmp;
            if (!parseString(obj, i, tmp)) return;
        } else {
            while (i < obj.size() && obj[i] != ',' && obj[i] != '}') i++;
        }
        skipWs(obj, i);
        if (i < obj.size() && obj[i] == ',') i++;
    }
}

} // namespace mini_json

} // namespace bh
