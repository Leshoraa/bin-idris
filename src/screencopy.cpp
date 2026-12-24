#include "screencopy.hpp"
#include "util.hpp"

#include "ext-foreign-toplevel-list-v1-client-protocol.h"
#include "ext-image-capture-source-v1-client-protocol.h"
#include "ext-image-copy-capture-v1-client-protocol.h"

#include <algorithm>
#include <cstring>
#include <fcntl.h>
#include <set>
#include <sys/mman.h>
#include <unistd.h>

namespace bh {

namespace {

constexpr uint32_t FMT_ARGB8888 = 0;
constexpr uint32_t FMT_XRGB8888 = 1;
constexpr uint32_t FMT_ABGR8888 = 0x34324241u;
constexpr uint32_t FMT_XBGR8888 = 0x34324258u;

} // namespace

void ShmBuffer::destroy() {
    if (buffer) { wl_buffer_destroy(buffer); buffer = nullptr; }
    if (pool) { wl_shm_pool_destroy(pool); pool = nullptr; }
    if (data && data != MAP_FAILED) { munmap(data, size); }
    data = nullptr;
    size = 0;
    if (fd >= 0) { close(fd); fd = -1; }
    width = height = stride = format = 0;
}

bool ShmBuffer::allocate(wl_shm* shm, uint32_t w, uint32_t h, uint32_t fmt) {
    destroy();
    if (!shm || w == 0 || h == 0 || w > 16384 || h > 16384) return false;
    uint32_t st = w * 4;
    size_t sz = static_cast<size_t>(st) * h;
    int mfd = memfd_create("bh-shm", MFD_CLOEXEC);
    if (mfd < 0) return false;
    if (ftruncate(mfd, static_cast<off_t>(sz)) != 0) {
        close(mfd);
        return false;
    }
    void* ptr = mmap(nullptr, sz, PROT_READ | PROT_WRITE, MAP_SHARED, mfd, 0);
    if (ptr == MAP_FAILED) {
        close(mfd);
        return false;
    }
    wl_shm_pool* p = wl_shm_create_pool(shm, mfd, static_cast<int32_t>(sz));
    if (!p) {
        munmap(ptr, sz);
        close(mfd);
        return false;
    }
    wl_buffer* b = wl_shm_pool_create_buffer(p, 0, static_cast<int32_t>(w), static_cast<int32_t>(h), static_cast<int32_t>(st), fmt);
    if (!b) {
        wl_shm_pool_destroy(p);
        munmap(ptr, sz);
        close(mfd);
        return false;
    }
    fd = mfd;
    data = ptr;
    size = sz;
    width = w;
    height = h;
    stride = st;
    format = fmt;
    pool = p;
    buffer = b;
    return true;
}

void CaptureSlot::destroyWaylandObjects() {
    if (frame) { ext_image_copy_capture_frame_v1_destroy(frame); frame = nullptr; }
    if (session) { ext_image_copy_capture_session_v1_destroy(session); session = nullptr; }
    if (source) { ext_image_capture_source_v1_destroy(source); source = nullptr; }
    shmBuf.destroy();
    awaitingFrame = false;
    pendingNext = false;
}

namespace {

void frameTransform(void*, ext_image_copy_capture_frame_v1*, uint32_t) {}
void frameDamage(void*, ext_image_copy_capture_frame_v1*, int32_t, int32_t, int32_t, int32_t) {}
void framePresTime(void*, ext_image_copy_capture_frame_v1*, uint32_t, uint32_t, uint32_t) {}

void frameReady(void* data, ext_image_copy_capture_frame_v1*) {
    auto* slot = static_cast<CaptureSlot*>(data);
    if (slot && slot->owner) {
        static_cast<ScreencopyManager*>(slot->owner)->onCaptureReadyCallback(*slot);
    }
}

void frameFailed(void* data, ext_image_copy_capture_frame_v1*, uint32_t) {
    auto* slot = static_cast<CaptureSlot*>(data);
    if (slot && slot->owner) {
        static_cast<ScreencopyManager*>(slot->owner)->onCaptureFailedCallback(*slot);
    }
}

const ext_image_copy_capture_frame_v1_listener kFrameListener = {
    .transform = frameTransform,
    .damage = frameDamage,
    .presentation_time = framePresTime,
    .ready = frameReady,
    .failed = frameFailed,
};

void sessBufferSize(void* data, ext_image_copy_capture_session_v1*, uint32_t w, uint32_t h) {
    auto* slot = static_cast<CaptureSlot*>(data);
    slot->reqWidth = w;
    slot->reqHeight = h;
}

void sessShmFormat(void* data, ext_image_copy_capture_session_v1*, uint32_t fmt) {
    auto* slot = static_cast<CaptureSlot*>(data);
    if (fmt == FMT_XRGB8888) slot->hasXrgb = true;
    else if (fmt == FMT_ARGB8888) slot->hasArgb = true;
    else if (fmt == FMT_XBGR8888) slot->hasXbgr = true;
    else if (fmt == FMT_ABGR8888) slot->hasAbgr = true;
}

void sessDmabufDev(void*, ext_image_copy_capture_session_v1*, wl_array*) {}
void sessDmabufFmt(void*, ext_image_copy_capture_session_v1*, uint32_t, wl_array*) {}

void sessDone(void* data, ext_image_copy_capture_session_v1*) {
    auto* slot = static_cast<CaptureSlot*>(data);
    if (slot && slot->owner) {
        static_cast<ScreencopyManager*>(slot->owner)->onSessionDoneCallback(*slot);
    }
}

void sessStopped(void* data, ext_image_copy_capture_session_v1*) {
    auto* slot = static_cast<CaptureSlot*>(data);
    if (slot && slot->owner) {
        static_cast<ScreencopyManager*>(slot->owner)->onSessionStoppedCallback(*slot);
    }
}

const ext_image_copy_capture_session_v1_listener kSessionListener = {
    .buffer_size = sessBufferSize,
    .shm_format = sessShmFormat,
    .dmabuf_device = sessDmabufDev,
    .dmabuf_format = sessDmabufFmt,
    .done = sessDone,
    .stopped = sessStopped,
};

void tlClosed(void* data, ext_foreign_toplevel_handle_v1* h) {
    auto* tl = static_cast<ForeignToplevel*>(data);
    tl->closed = true;
    if (tl->owner) {
        static_cast<ScreencopyManager*>(tl->owner)->onToplevelRemoved(h);
    }
}
void tlDone(void*, ext_foreign_toplevel_handle_v1*) {}
void tlTitle(void* data, ext_foreign_toplevel_handle_v1*, const char* title) {
    auto* tl = static_cast<ForeignToplevel*>(data);
    tl->title = title ? title : "";
}
void tlAppId(void* data, ext_foreign_toplevel_handle_v1*, const char* appId) {
    auto* tl = static_cast<ForeignToplevel*>(data);
    tl->appId = appId ? appId : "";
}
void tlIdentifier(void* data, ext_foreign_toplevel_handle_v1*, const char* id) {
    auto* tl = static_cast<ForeignToplevel*>(data);
    tl->identifier = id ? id : "";
}

const ext_foreign_toplevel_handle_v1_listener kToplevelListener = {
    .closed = tlClosed,
    .done = tlDone,
    .title = tlTitle,
    .app_id = tlAppId,
    .identifier = tlIdentifier,
};

} // namespace

ScreencopyManager::~ScreencopyManager() {
    destroy();
}

void ScreencopyManager::destroy() {
    outputSlot_.destroyWaylandObjects();
    for (auto& kv : windowSlots_) {
        kv.second->destroyWaylandObjects();
        delete kv.second;
    }
    windowSlots_.clear();
    for (auto* tl : toplevels_) {
        if (tl->handle) ext_foreign_toplevel_handle_v1_destroy(tl->handle);
        delete tl;
    }
    toplevels_.clear();
    if (copyMgr_) { ext_image_copy_capture_manager_v1_destroy(copyMgr_); copyMgr_ = nullptr; }
    if (toplevelSrcMgr_) { ext_foreign_toplevel_image_capture_source_manager_v1_destroy(toplevelSrcMgr_); toplevelSrcMgr_ = nullptr; }
    if (outputSrcMgr_) { ext_output_image_capture_source_manager_v1_destroy(outputSrcMgr_); outputSrcMgr_ = nullptr; }
    if (toplevelList_) { ext_foreign_toplevel_list_v1_destroy(toplevelList_); toplevelList_ = nullptr; }
}

void ScreencopyManager::bindGlobal(wl_registry* reg, uint32_t name, const char* interface, uint32_t version) {
    if (std::strcmp(interface, ext_foreign_toplevel_list_v1_interface.name) == 0) {
        toplevelList_ = static_cast<ext_foreign_toplevel_list_v1*>(
            wl_registry_bind(reg, name, &ext_foreign_toplevel_list_v1_interface, std::min(version, 1u)));
        static const ext_foreign_toplevel_list_v1_listener listListener = {
            .toplevel = [](void* data, ext_foreign_toplevel_list_v1*, ext_foreign_toplevel_handle_v1* h) {
                auto* self = static_cast<ScreencopyManager*>(data);
                auto* tl = new ForeignToplevel();
                tl->handle = h;
                tl->owner = self;
                ext_foreign_toplevel_handle_v1_add_listener(h, &kToplevelListener, tl);
                self->toplevels_.push_back(tl);
            },
            .finished = [](void*, ext_foreign_toplevel_list_v1*) {}
        };
        ext_foreign_toplevel_list_v1_add_listener(toplevelList_, &listListener, this);
    } else if (std::strcmp(interface, ext_output_image_capture_source_manager_v1_interface.name) == 0) {
        outputSrcMgr_ = static_cast<ext_output_image_capture_source_manager_v1*>(
            wl_registry_bind(reg, name, &ext_output_image_capture_source_manager_v1_interface, std::min(version, 1u)));
    } else if (std::strcmp(interface, ext_foreign_toplevel_image_capture_source_manager_v1_interface.name) == 0) {
        toplevelSrcMgr_ = static_cast<ext_foreign_toplevel_image_capture_source_manager_v1*>(
            wl_registry_bind(reg, name, &ext_foreign_toplevel_image_capture_source_manager_v1_interface, std::min(version, 1u)));
    } else if (std::strcmp(interface, ext_image_copy_capture_manager_v1_interface.name) == 0) {
        copyMgr_ = static_cast<ext_image_copy_capture_manager_v1*>(
            wl_registry_bind(reg, name, &ext_image_copy_capture_manager_v1_interface, std::min(version, 1u)));
    }
}

void ScreencopyManager::onToplevelRemoved(ext_foreign_toplevel_handle_v1* h) {
    for (auto it = toplevels_.begin(); it != toplevels_.end(); ++it) {
        if ((*it)->handle == h) {
            ext_foreign_toplevel_handle_v1_destroy(h);
            delete *it;
            toplevels_.erase(it);
            break;
        }
    }
}

size_t ScreencopyManager::liveWindowCount() const {
    size_t c = 0;
    for (const auto& kv : windowSlots_) {
        if (kv.second->hasContent) c++;
    }
    return c;
}

void ScreencopyManager::startSlotSession(CaptureSlot& slot, ext_image_capture_source_v1* src) {
    slot.owner = this;
    slot.source = src;
    slot.stopped = false;
    slot.dirty = false;
    slot.pendingNext = false;
    slot.awaitingFrame = false;
    slot.formatReady = false;
    slot.reqWidth = 0;
    slot.reqHeight = 0;
    slot.retryAfter = 0.0;
    slot.hasXrgb = slot.hasArgb = slot.hasXbgr = slot.hasAbgr = false;
    slot.formatFound = false;
    slot.session = ext_image_copy_capture_manager_v1_create_session(copyMgr_, src, 0);
    ext_image_copy_capture_session_v1_add_listener(slot.session, &kSessionListener, &slot);
}

bool ScreencopyManager::startOutputCapture(wl_output* output) {
    if (!hasOutputCapture() || !output) return false;
    outputSlot_.destroyWaylandObjects();
    outputSlot_.oneShot = true;
    outputSlot_.hasContent = false;
    outputSlot_.dirty = false;
    outputSlot_.key = "__output__";
    auto* src = ext_output_image_capture_source_manager_v1_create_source(outputSrcMgr_, output);
    if (!src) return false;
    startSlotSession(outputSlot_, src);
    return true;
}

void ScreencopyManager::onSessionDoneCallback(CaptureSlot& slot) {
    if (slot.stopped || !shm_ || !slot.session) return;
    if (slot.hasXrgb) {
        slot.chosenFormat = FMT_XRGB8888;
        slot.isBgra = true;
        slot.hasAlpha = false;
        slot.formatFound = true;
    } else if (slot.hasArgb) {
        slot.chosenFormat = FMT_ARGB8888;
        slot.isBgra = true;
        slot.hasAlpha = true;
        slot.formatFound = true;
    } else if (slot.hasXbgr) {
        slot.chosenFormat = FMT_XBGR8888;
        slot.isBgra = false;
        slot.hasAlpha = false;
        slot.formatFound = true;
    } else if (slot.hasAbgr) {
        slot.chosenFormat = FMT_ABGR8888;
        slot.isBgra = false;
        slot.hasAlpha = true;
        slot.formatFound = true;
    }
    if (!slot.formatFound || slot.reqWidth == 0 || slot.reqHeight == 0) return;

    if (slot.shmBuf.width != slot.reqWidth || slot.shmBuf.height != slot.reqHeight || slot.shmBuf.format != slot.chosenFormat) {
        if (!slot.shmBuf.allocate(shm_, slot.reqWidth, slot.reqHeight, slot.chosenFormat)) {
            return;
        }
    }
    slot.formatReady = true;
    if (!slot.awaitingFrame && !slot.dirty) {
        submitNextCapture(slot);
    }
}

void ScreencopyManager::submitNextCapture(CaptureSlot& slot) {
    if (slot.stopped || slot.awaitingFrame || !slot.session || !slot.formatReady || !slot.shmBuf.buffer) return;
    slot.frame = ext_image_copy_capture_session_v1_create_frame(slot.session);
    ext_image_copy_capture_frame_v1_add_listener(slot.frame, &kFrameListener, &slot);
    ext_image_copy_capture_frame_v1_attach_buffer(slot.frame, slot.shmBuf.buffer);
    ext_image_copy_capture_frame_v1_damage_buffer(slot.frame, 0, 0, static_cast<int32_t>(slot.shmBuf.width), static_cast<int32_t>(slot.shmBuf.height));
    ext_image_copy_capture_frame_v1_capture(slot.frame);
    slot.awaitingFrame = true;
    slot.pendingNext = false;
}

void ScreencopyManager::onCaptureReadyCallback(CaptureSlot& slot) {
    if (slot.frame) {
        ext_image_copy_capture_frame_v1_destroy(slot.frame);
        slot.frame = nullptr;
    }
    slot.awaitingFrame = false;
    slot.hasContent = true;
    slot.dirty = true;
    anyNewFrame = true;

    if (slot.oneShot) {
        if (slot.shmBuf.data && slot.shmBuf.size > 0) {
            slot.savedPixels.resize(slot.shmBuf.size);
            std::memcpy(slot.savedPixels.data(), slot.shmBuf.data, slot.shmBuf.size);
            slot.savedW = slot.shmBuf.width;
            slot.savedH = slot.shmBuf.height;
            slot.savedIsBgra = slot.isBgra;
            slot.savedHasAlpha = slot.hasAlpha;
        }
        slot.destroyWaylandObjects();
        slot.stopped = true;
    } else {
        // Wait for renderer to upload this buffer before submitting next capture (tear-free!)
        slot.pendingNext = true;
    }
}

void ScreencopyManager::onCaptureFailedCallback(CaptureSlot& slot) {
    if (slot.frame) {
        ext_image_copy_capture_frame_v1_destroy(slot.frame);
        slot.frame = nullptr;
    }
    slot.awaitingFrame = false;
    if (slot.oneShot) {
        slot.destroyWaylandObjects();
        slot.stopped = true;
    } else {
        slot.retryAfter = nowSec() + 0.15;
    }
}

void ScreencopyManager::onSessionStoppedCallback(CaptureSlot& slot) {
    slot.stopped = true;
    slot.destroyWaylandObjects();
}

void ScreencopyManager::syncLiveWindows(const std::vector<HyprWindow>& activeWins) {
    if (!hasToplevelCapture()) return;

    std::set<std::string> wanted;
    std::set<ForeignToplevel*> usedHandles;

    for (const auto& w : activeWins) {
        if (w.bareAddr.empty()) continue;
        wanted.insert(w.bareAddr);

        auto existing = windowSlots_.find(w.bareAddr);
        if (existing != windowSlots_.end() && !existing->second->stopped) {
            continue;
        }

        // Match foreign toplevel handle: identifier -> (appId+title) -> unique (appId)
        ForeignToplevel* best = nullptr;
        std::string wClsLow = toLower(w.cls);
        std::string wTitleLow = toLower(w.title);
        for (auto* tl : toplevels_) {
            if (tl->closed || usedHandles.count(tl)) continue;
            if (!tl->identifier.empty() && normalizeHexAddr(tl->identifier) == w.bareAddr) {
                best = tl;
                break;
            }
        }
        if (!best) {
            for (auto* tl : toplevels_) {
                if (tl->closed || usedHandles.count(tl)) continue;
                if (!wClsLow.empty() && toLower(tl->appId) == wClsLow && toLower(tl->title) == wTitleLow) {
                    best = tl;
                    break;
                }
            }
        }
        if (!best && !wClsLow.empty()) {
            ForeignToplevel* candidate = nullptr;
            int candCount = 0;
            for (auto* tl : toplevels_) {
                if (tl->closed || usedHandles.count(tl)) continue;
                if (toLower(tl->appId) == wClsLow) {
                    candidate = tl;
                    candCount++;
                }
            }
            if (candCount == 1) {
                int winCount = 0;
                for (const auto& ow : activeWins) {
                    if (toLower(ow.cls) == wClsLow && windowSlots_.count(ow.bareAddr) == 0) {
                        winCount++;
                    }
                }
                if (winCount <= 1) best = candidate;
            }
        }
        if (!best || !best->handle) continue;
        usedHandles.insert(best);

        CaptureSlot* slot = nullptr;
        if (existing != windowSlots_.end()) {
            slot = existing->second;
            slot->destroyWaylandObjects();
        } else {
            slot = new CaptureSlot();
            slot->key = w.bareAddr;
            slot->oneShot = false;
            windowSlots_[w.bareAddr] = slot;
        }
        auto* src = ext_foreign_toplevel_image_capture_source_manager_v1_create_source(toplevelSrcMgr_, best->handle);
        if (src) {
            startSlotSession(*slot, src);
        }
    }

    // Prune windows no longer active
    for (auto it = windowSlots_.begin(); it != windowSlots_.end();) {
        if (wanted.count(it->first) == 0) {
            it->second->destroyWaylandObjects();
            delete it->second;
            it = windowSlots_.erase(it);
        } else {
            ++it;
        }
    }
}

void ScreencopyManager::tick(double now) {
    for (auto& kv : windowSlots_) {
        CaptureSlot& s = *kv.second;
        if (!s.stopped && s.formatReady && !s.awaitingFrame && !s.dirty && !s.pendingNext && s.retryAfter > 0.0 && now >= s.retryAfter) {
            s.retryAfter = 0.0;
            submitNextCapture(s);
        }
    }
}

} // namespace bh
