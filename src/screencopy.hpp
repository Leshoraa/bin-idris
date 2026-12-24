#pragma once

#include "hypr_ipc.hpp"
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>
#include <wayland-client.h>

struct ext_foreign_toplevel_list_v1;
struct ext_foreign_toplevel_handle_v1;
struct ext_output_image_capture_source_manager_v1;
struct ext_foreign_toplevel_image_capture_source_manager_v1;
struct ext_image_copy_capture_manager_v1;
struct ext_image_capture_source_v1;
struct ext_image_copy_capture_session_v1;
struct ext_image_copy_capture_frame_v1;

namespace bh {

struct ShmBuffer {
    int fd = -1;
    void* data = nullptr;
    size_t size = 0;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t stride = 0;
    uint32_t format = 0;
    wl_shm_pool* pool = nullptr;
    wl_buffer* buffer = nullptr;

    void destroy();
    bool allocate(wl_shm* shm, uint32_t w, uint32_t h, uint32_t fmt);
};

struct CaptureSlot {
    bool oneShot = false;
    bool stopped = false;
    bool hasContent = false;
    bool dirty = false;
    bool pendingNext = false;
    bool awaitingFrame = false;
    bool formatReady = false;
    bool isBgra = true;
    bool hasAlpha = false;
    uint32_t reqWidth = 0;
    uint32_t reqHeight = 0;
    uint32_t chosenFormat = 1; // WL_SHM_FORMAT_XRGB8888
    bool formatFound = false;
    bool hasXrgb = false, hasArgb = false, hasXbgr = false, hasAbgr = false;
    double retryAfter = 0.0;

    std::string key;
    ext_image_capture_source_v1* source = nullptr;
    ext_image_copy_capture_session_v1* session = nullptr;
    ext_image_copy_capture_frame_v1* frame = nullptr;
    ShmBuffer shmBuf;

    // Optional persistent copy for one-shot output snapshot
    std::vector<uint8_t> savedPixels;
    uint32_t savedW = 0;
    uint32_t savedH = 0;
    bool savedIsBgra = true;
    bool savedHasAlpha = false;

    void* owner = nullptr;
    void destroyWaylandObjects();
};

struct ForeignToplevel {
    ext_foreign_toplevel_handle_v1* handle = nullptr;
    std::string title;
    std::string appId;
    std::string identifier;
    bool closed = false;
    void* owner = nullptr;
};

class ScreencopyManager {
public:
    ScreencopyManager() = default;
    ~ScreencopyManager();

    void setWlShm(wl_shm* shm) { shm_ = shm; }
    void bindGlobal(wl_registry* reg, uint32_t name, const char* interface, uint32_t version);

    bool hasOutputCapture() const { return outputSrcMgr_ && copyMgr_ && shm_; }
    bool hasToplevelCapture() const { return toplevelList_ && toplevelSrcMgr_ && copyMgr_ && shm_; }
    size_t toplevelCount() const { return toplevels_.size(); }
    size_t liveWindowCount() const;

    bool startOutputCapture(wl_output* output);
    void syncLiveWindows(const std::vector<HyprWindow>& activeWins);
    void tick(double now);

    // Output snapshot state
    bool outputReady() const { return outputSlot_.hasContent; }
    const CaptureSlot& outputSlot() const { return outputSlot_; }
    bool consumeOutputDirty() {
        bool d = outputSlot_.dirty;
        outputSlot_.dirty = false;
        return d;
    }
    void releaseOutputPixels() {
        std::vector<uint8_t>().swap(outputSlot_.savedPixels);
    }

    // Live per-window slots (keyed by HyprWindow::bareAddr)
    std::unordered_map<std::string, CaptureSlot*>& windowSlots() { return windowSlots_; }
    void submitNextCapture(CaptureSlot& slot);

    void onCaptureReadyCallback(CaptureSlot& slot);
    void onCaptureFailedCallback(CaptureSlot& slot);
    void onSessionDoneCallback(CaptureSlot& slot);
    void onSessionStoppedCallback(CaptureSlot& slot);
    void onToplevelRemoved(ext_foreign_toplevel_handle_v1* h);

    bool anyNewFrame = false;
    void destroy();

private:
    wl_shm* shm_ = nullptr;
    ext_foreign_toplevel_list_v1* toplevelList_ = nullptr;
    ext_output_image_capture_source_manager_v1* outputSrcMgr_ = nullptr;
    ext_foreign_toplevel_image_capture_source_manager_v1* toplevelSrcMgr_ = nullptr;
    ext_image_copy_capture_manager_v1* copyMgr_ = nullptr;

    CaptureSlot outputSlot_;
    std::vector<ForeignToplevel*> toplevels_;
    std::unordered_map<std::string, CaptureSlot*> windowSlots_;

    void startSlotSession(CaptureSlot& slot, ext_image_capture_source_v1* src);
};

} // namespace bh
