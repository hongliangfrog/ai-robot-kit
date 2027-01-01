// 小型 JSON 解析器（只解析，不序列化）。用于读取安全配置、归一化参数、模型描述和黄金用例。
// 不引入第三方依赖（ADR-0008、ADR-0009）。非实时路径使用，出错抛 JsonError。
#pragma once

#include <cstddef>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace emb::runtime {

class JsonError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

class Json {
 public:
  enum class Type { kNull, kBool, kNumber, kString, kArray, kObject };

  Json() = default;
  static Json parse(const std::string& text);
  static Json parse_file(const std::string& path);

  Type type() const { return type_; }
  bool is_null() const { return type_ == Type::kNull; }
  bool is_number() const { return type_ == Type::kNumber; }
  bool is_string() const { return type_ == Type::kString; }
  bool is_array() const { return type_ == Type::kArray; }
  bool is_object() const { return type_ == Type::kObject; }
  bool is_bool() const { return type_ == Type::kBool; }

  double as_number() const;
  bool as_bool() const;
  const std::string& as_string() const;
  const std::vector<Json>& as_array() const;
  const std::map<std::string, Json>& as_object() const;

  bool contains(const std::string& key) const;
  const Json& at(const std::string& key) const;
  const Json& at(std::size_t index) const;
  std::size_t size() const;

  // 便捷转换：数字数组 → vector<double>；任何元素为 null 时抛出（未标定）。
  std::vector<double> as_doubles(const std::string& what = "array") const;
  // 二维数字数组 → 行优先展平，同时返回行列数。
  std::vector<double> as_matrix(std::size_t* rows, std::size_t* cols) const;

 private:
  friend class JsonParser;
  Type type_ = Type::kNull;
  bool bool_ = false;
  double number_ = 0.0;
  std::string string_;
  std::vector<Json> array_;
  std::map<std::string, Json> object_;
};

}  // namespace emb::runtime
