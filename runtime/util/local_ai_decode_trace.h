// Local Model Host opt-in diagnostics. No inference policy or return values change.
#ifndef LITERT_LM_RUNTIME_UTIL_LOCAL_AI_DECODE_TRACE_H_
#define LITERT_LM_RUNTIME_UTIL_LOCAL_AI_DECODE_TRACE_H_
#include <algorithm>
#include <cstring>
#include <mutex>
#include <string>
#include "absl/strings/escaping.h"
#include "absl/strings/str_cat.h"
#if defined(__ANDROID__)
#include <android/log.h>
#include <sys/system_properties.h>
#endif
namespace litert::lm {
// Local Model Host serializes inference for its single engine. The ID is set
// only at its JNI send boundary and cleared after the terminal JNI callback.
inline std::mutex local_ai_trace_mutex;
inline std::string local_ai_trace_id;
inline bool LocalAiTraceFlag(const char* property) {
#if defined(__ANDROID__)
  char value[PROP_VALUE_MAX] = {};
  __system_property_get(property, value);
  return std::strcmp(value, "DEBUG") == 0;
#else
  return false;
#endif
}
inline void LocalAiTraceSetId(const std::string& id) {
  std::lock_guard<std::mutex> lock(local_ai_trace_mutex);
  const bool valid = id.size() == 36 && std::all_of(id.begin(), id.end(), [](char c) {
    return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') ||
           (c >= 'A' && c <= 'F') || c == '-';
  });
  local_ai_trace_id = LocalAiTraceFlag("log.tag.LocalAiVisionNative") && valid ? id : "";
}
inline void LocalAiTrace(const std::string& event) {
#if defined(__ANDROID__)
  if (!LocalAiTraceFlag("log.tag.LocalAiVisionNative")) return;
  std::lock_guard<std::mutex> lock(local_ai_trace_mutex);
  if (!local_ai_trace_id.empty()) __android_log_print(ANDROID_LOG_DEBUG,
      "LocalAiVisionNative", "client=%s %s", local_ai_trace_id.c_str(), event.c_str());
#endif
}
inline void LocalAiTraceText(const std::string& stage, const std::string& text) {
  if (!LocalAiTraceFlag("log.tag.LocalAiVisionText")) return;
  const std::string escaped = absl::CEscape(text);
  const size_t parts = std::max<size_t>(1, (escaped.size() + 1799) / 1800);
  for (size_t i = 0; i < parts; ++i) LocalAiTrace(absl::StrCat(
      "event=", stage, " part=", i + 1, "/", parts,
      " text=\"", escaped.substr(i * 1800, 1800), "\""));
}
}  // namespace litert::lm
#endif
