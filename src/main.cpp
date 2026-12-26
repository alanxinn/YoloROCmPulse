#include "engine.hpp"
int main(int argc, char **argv) {
    try {
        Args a(argc, argv);
        if (a.help) {
            cout << "yolo [detect|segment|pose|obb|classify|semantic|depth] train|val model=... data=... "
                    "device=0\n"
                 << "yolo train model=yolo26n.pt data=coco8.yaml epochs=1 batch=4 imgsz=640\n"
                 << "yolo train model=runs/detect/train/weights/last.ckpt resume=True epochs=100\n";
            return 0;
        }
        require(a.get("device", "0").find_first_not_of("0123456789") == Str::npos,
                "device must be a single ROCm GPU index (e.g. device=0), CPU fallback disabled");
        int id = a.integer("device", 0);
        Device dev(id);
        if (a.mode == "checks")
            return 0;
        cv::setNumThreads(max(1, a.integer("workers", 4)));
        auto base = fs::canonical("/proc/self/exe").parent_path().parent_path();
        Trainer{a, base}.execute(dev);
        syncGPU();
        return 0;
    } catch (const exception &e) {
        cerr << "yolo: " << e.what() << endl;
        return 1;
    }
}
