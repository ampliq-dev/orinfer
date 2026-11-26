// ink_chat.h — Inkling-2's chat format for one text turn (formerly fe::chat_turn in engine/frontend.cpp). The image
// variant is vis::append_user_turn (vision.cpp); the server renders the same format in serve/.
#pragma once
#include <string>

namespace ink {
// one user turn followed by the model header; first = start of the conversation (system prompt and the
// thinking-effort line, effort printed like the template does)
inline std::string chat_turn(const std::string& user, bool first, const std::string& system, const std::string& effort) {
    std::string s;
    if (first) {
        if (!system.empty()) s += "<|message_system|><|content_text|>" + system + "<|end_message|>";
        s += "<|message_system|><|content_text|>Thinking effort level: " + effort + "<|end_message|>";
    }
    s += "<|message_user|><|content_text|>" + user + "<|end_message|><|message_model|>";
    return s;
}
}  // namespace ink
