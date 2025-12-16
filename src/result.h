#ifndef LSM_ANN_RESULT_H
#define LSM_ANN_RESULT_H

#include <expected>
#include <iostream>
#include <string>

namespace lsmann {

struct Error {
  enum Code { IllegalArgument, NotFound, DbError, Corrupted, System };

  Code code;
  std::string message;
};

inline auto IllegalArgument(const std::string &message) {
  return std::unexpected(Error{Error::Code::IllegalArgument, message});
}

inline auto NotFound(const std::string &message) {
  return std::unexpected(Error{Error::Code::NotFound, message});
}

inline auto DbError(const std::string &message) {
  return std::unexpected(Error{Error::Code::DbError, message});
}

inline auto Corrupted(const std::string &message) {
  return std::unexpected(Error{Error::Code::Corrupted, message});
}

inline auto System(const std::string &message) {
  return std::unexpected(Error{Error::Code::System, message});
}

template <typename T> using Result = std::expected<T, Error>;

#define RETURN_IF_ERROR(expr)                                                  \
  {                                                                            \
    auto _res_##__LINE__ = (expr);                                             \
    if (!_res_##__LINE__) {                                                    \
      return std::unexpected(_res_##__LINE__.error());                         \
    }                                                                          \
  }

#define LOG_IF_ERROR(expr)                                                     \
  {                                                                            \
    auto _res_##__LINE__ = (expr);                                             \
    if (!_res_##__LINE__) {                                                    \
      std::cerr << "Error: " << _res_##__LINE__.error().message << std::endl;  \
    }                                                                          \
  }

#define ASSIGN_OR_RETURN(lhs, expr)                                            \
  auto _res_##__LINE__ = (expr);                                               \
  if (!_res_##__LINE__) {                                                      \
    return std::unexpected(_res_##__LINE__.error());                           \
  }                                                                            \
  lhs = *_res_##__LINE__;

#define ROCKSDB_RETURN_IF_ERROR(expr)                                          \
  {                                                                            \
    auto s_ = (expr);                                                          \
    if (s_.IsNotFound()) {                                                     \
      std::string msg = std::format("ROCKSDB_RETURN_IF_ERROR: Not found ");    \
      std::cerr << msg << std::endl;                                           \
      return NotFound(s_.ToString());                                          \
    }                                                                          \
    if (!s_.ok()) {                                                            \
      return DbError(s_.ToString());                                           \
    }                                                                          \
  }

#define LOG_AND_CONTINUE_IF_NOT_FOUND(expr)                                    \
  {                                                                            \
    auto __res = (expr);                                                       \
    if (!__res) {                                                              \
      if (__res.error().code == Error::Code::NotFound) {                       \
        std::cerr << "Ignored NotFound: " + __res.error().message              \
                  << std::endl;                                                \
        continue;                                                              \
      }                                                                        \
      return std::unexpected(__res.error());                                   \
    }                                                                          \
  }

#define ASSIGN_OR_CONTINUE_IF_NOT_FOUND(lhs, expr)                             \
  auto __res_##lhs = (expr);                                                   \
  if (!__res_##lhs) {                                                          \
    if (__res_##lhs.error().code == Error::Code::NotFound) {                   \
      continue;                                                                \
    }                                                                          \
    return std::unexpected(__res_##lhs.error());                               \
  }                                                                            \
  lhs = *std::move(__res_##lhs);

} // namespace lsmann

#endif // LSM_ANN_RESULT_H