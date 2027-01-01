#include "emb_runtime/json.hpp"

#include <cctype>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <sstream>

namespace emb::runtime {

class JsonParser {
 public:
  explicit JsonParser(const std::string& text) : s_(text) {}

  Json parse_document() {
    Json v = parse_value(0);
    skip_ws();
    if (pos_ != s_.size()) fail("文档结尾有多余内容");
    return v;
  }

 private:
  static constexpr int kMaxDepth = 64;
  const std::string& s_;
  std::size_t pos_ = 0;

  [[noreturn]] void fail(const std::string& msg) const {
    throw JsonError("JSON 解析错误（位置 " + std::to_string(pos_) + "）：" + msg);
  }

  void skip_ws() {
    while (pos_ < s_.size() && std::isspace(static_cast<unsigned char>(s_[pos_]))) ++pos_;
  }

  char peek() {
    skip_ws();
    if (pos_ >= s_.size()) fail("意外的文档结尾");
    return s_[pos_];
  }

  void expect(char c) {
    if (peek() != c) fail(std::string("期望 '") + c + "'");
    ++pos_;
  }

  bool consume_literal(const char* lit) {
    std::size_t n = std::char_traits<char>::length(lit);
    if (s_.compare(pos_, n, lit) == 0) {
      pos_ += n;
      return true;
    }
    return false;
  }

  Json parse_value(int depth) {
    if (depth > kMaxDepth) fail("嵌套过深");
    char c = peek();
    Json v;
    if (c == '{') {
      v.type_ = Json::Type::kObject;
      ++pos_;
      if (peek() == '}') {
        ++pos_;
        return v;
      }
      while (true) {
        if (peek() != '"') fail("对象键必须是字符串");
        std::string key = parse_string();
        expect(':');
        v.object_[key] = parse_value(depth + 1);
        char d = peek();
        ++pos_;
        if (d == '}') break;
        if (d != ',') fail("期望 ',' 或 '}'");
      }
      return v;
    }
    if (c == '[') {
      v.type_ = Json::Type::kArray;
      ++pos_;
      if (peek() == ']') {
        ++pos_;
        return v;
      }
      while (true) {
        v.array_.push_back(parse_value(depth + 1));
        char d = peek();
        ++pos_;
        if (d == ']') break;
        if (d != ',') fail("期望 ',' 或 ']'");
      }
      return v;
    }
    if (c == '"') {
      v.type_ = Json::Type::kString;
      v.string_ = parse_string();
      return v;
    }
    if (consume_literal("true")) {
      v.type_ = Json::Type::kBool;
      v.bool_ = true;
      return v;
    }
    if (consume_literal("false")) {
      v.type_ = Json::Type::kBool;
      return v;
    }
    if (consume_literal("null")) return v;
    return parse_number();
  }

  Json parse_number() {
    std::size_t start = pos_;
    if (pos_ < s_.size() && (s_[pos_] == '-' || s_[pos_] == '+')) ++pos_;
    while (pos_ < s_.size() &&
           (std::isdigit(static_cast<unsigned char>(s_[pos_])) || s_[pos_] == '.' || s_[pos_] == 'e' ||
            s_[pos_] == 'E' || s_[pos_] == '-' || s_[pos_] == '+')) {
      ++pos_;
    }
    if (start == pos_) fail("无法识别的值");
    std::string tok = s_.substr(start, pos_ - start);
    char* end = nullptr;
    double d = std::strtod(tok.c_str(), &end);
    if (end == nullptr || *end != '\0' || !std::isfinite(d)) fail("非法数字 " + tok);
    Json v;
    v.type_ = Json::Type::kNumber;
    v.number_ = d;
    return v;
  }

  static void append_utf8(std::string& out, unsigned cp) {
    if (cp < 0x80) {
      out.push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
      out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
      out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
      out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
      out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
      out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
      out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
      out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
      out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
      out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
  }

  unsigned parse_hex4() {
    if (pos_ + 4 > s_.size()) fail("\\u 转义不完整");
    unsigned cp = 0;
    for (int i = 0; i < 4; ++i) {
      char h = s_[pos_++];
      cp <<= 4;
      if (h >= '0' && h <= '9') cp |= static_cast<unsigned>(h - '0');
      else if (h >= 'a' && h <= 'f') cp |= static_cast<unsigned>(h - 'a' + 10);
      else if (h >= 'A' && h <= 'F') cp |= static_cast<unsigned>(h - 'A' + 10);
      else fail("\\u 转义含非十六进制字符");
    }
    return cp;
  }

  std::string parse_string() {
    expect('"');
    std::string out;
    while (true) {
      if (pos_ >= s_.size()) fail("字符串未结束");
      char c = s_[pos_++];
      if (c == '"') break;
      if (c != '\\') {
        out.push_back(c);
        continue;
      }
      if (pos_ >= s_.size()) fail("转义不完整");
      char e = s_[pos_++];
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
          unsigned cp = parse_hex4();
          if (cp >= 0xD800 && cp <= 0xDBFF) {  // 代理对
            if (pos_ + 2 > s_.size() || s_[pos_] != '\\' || s_[pos_ + 1] != 'u') fail("代理对不完整");
            pos_ += 2;
            unsigned lo = parse_hex4();
            if (lo < 0xDC00 || lo > 0xDFFF) fail("代理对非法");
            cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
          }
          append_utf8(out, cp);
          break;
        }
        default: fail("未知转义");
      }
    }
    return out;
  }
};

Json Json::parse(const std::string& text) { return JsonParser(text).parse_document(); }

Json Json::parse_file(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw JsonError("无法打开文件：" + path);
  std::stringstream ss;
  ss << f.rdbuf();
  try {
    return parse(ss.str());
  } catch (const JsonError& e) {
    throw JsonError(path + "：" + e.what());
  }
}

double Json::as_number() const {
  if (type_ != Type::kNumber) throw JsonError("期望数字");
  return number_;
}
bool Json::as_bool() const {
  if (type_ != Type::kBool) throw JsonError("期望布尔值");
  return bool_;
}
const std::string& Json::as_string() const {
  if (type_ != Type::kString) throw JsonError("期望字符串");
  return string_;
}
const std::vector<Json>& Json::as_array() const {
  if (type_ != Type::kArray) throw JsonError("期望数组");
  return array_;
}
const std::map<std::string, Json>& Json::as_object() const {
  if (type_ != Type::kObject) throw JsonError("期望对象");
  return object_;
}
bool Json::contains(const std::string& key) const {
  return type_ == Type::kObject && object_.count(key) > 0;
}
const Json& Json::at(const std::string& key) const {
  const auto& o = as_object();
  auto it = o.find(key);
  if (it == o.end()) throw JsonError("缺少字段 " + key);
  return it->second;
}
const Json& Json::at(std::size_t index) const {
  const auto& a = as_array();
  if (index >= a.size()) throw JsonError("数组下标越界");
  return a[index];
}
std::size_t Json::size() const {
  if (type_ == Type::kArray) return array_.size();
  if (type_ == Type::kObject) return object_.size();
  throw JsonError("size() 只适用于数组和对象");
}

std::vector<double> Json::as_doubles(const std::string& what) const {
  if (type_ != Type::kArray) throw JsonError(what + " 应为数组");
  std::vector<double> out;
  out.reserve(array_.size());
  for (const auto& v : array_) {
    if (v.is_null()) throw JsonError(what + " 含 null：真机尚未标定");
    out.push_back(v.as_number());
  }
  return out;
}

std::vector<double> Json::as_matrix(std::size_t* rows, std::size_t* cols) const {
  const auto& a = as_array();
  std::vector<double> out;
  std::size_t c = 0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    auto row = a[i].as_doubles("矩阵行");
    if (i == 0) c = row.size();
    if (row.size() != c) throw JsonError("矩阵各行长度不一致");
    out.insert(out.end(), row.begin(), row.end());
  }
  if (rows != nullptr) *rows = a.size();
  if (cols != nullptr) *cols = c;
  return out;
}

}  // namespace emb::runtime
