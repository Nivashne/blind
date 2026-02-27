# Importing necessary libraries.
import argparse
import time
from pathlib import Path

import cv2
import torch
import torch.backends.cudnn as cudnn

import random   # 🔥 FIXED: needed for colors
import numpy as np

# PyTorch compatibility fix for old YOLO weights
import torch.serialization
from numpy.core.multiarray import _reconstruct
torch.serialization.add_safe_globals([_reconstruct, np.ndarray])

from models.experimental import attempt_load
from utils.datasets import LoadStreams, LoadImages
from utils.general import check_img_size, non_max_suppression, scale_coords, \
    strip_optimizer, set_logging, increment_path
from utils.plots import plot_one_box
from utils.torch_utils import select_device, time_synchronized

from voice_alert_system import generate_voice_alert


def cleanup():
    cv2.destroyAllWindows()


def detect(opt, save_img=False):
    source, weights, imgsz = opt.source, opt.weights, opt.img_size
    webcam = source.isnumeric()

    save_dir = Path(increment_path(Path("../Results") / opt.name, exist_ok=opt.exist_ok))
    save_dir.mkdir(parents=True, exist_ok=True)

    set_logging()
    device = select_device(opt.device)
    half = device.type != 'cpu'

    # Load model
    model = attempt_load(weights, map_location=device)
    imgsz = check_img_size(imgsz, s=model.stride.max())

    if half:
        model.half()

    # Dataset
    if webcam:
        cudnn.benchmark = True
        dataset = LoadStreams(source, img_size=imgsz)
    else:
        dataset = LoadImages(source, img_size=imgsz)

    names = model.module.names if hasattr(model, 'module') else model.names
    colors = [[random.randint(0,255) for _ in range(3)] for _ in names]

    try:
        img = torch.zeros((1,3,imgsz,imgsz), device=device)
        _ = model(img.half() if half else img)

        for path, img, im0s, vid_cap in dataset:

            img = torch.from_numpy(img).to(device)
            img = img.half() if half else img.float()
            img /= 255.0
            if img.ndimension()==3:
                img = img.unsqueeze(0)

            t1 = time_synchronized()
            pred = model(img)[0]
            pred = non_max_suppression(pred, opt.conf_thres, opt.iou_thres)
            t2 = time_synchronized()

            for i, det in enumerate(pred):

                im0 = im0s[i].copy() if webcam else im0s

                if len(det):
                    det[:, :4] = scale_coords(img.shape[2:], det[:, :4], im0.shape).round()

                    for *xyxy, conf, cls in reversed(det):
                        label = f"{names[int(cls)]} {conf:.2f}"
                        plot_one_box(xyxy, im0, label=label,
                                     color=colors[int(cls)], line_thickness=3)

                        # 🔊 Voice alert
                        generate_voice_alert(opt.language_choice, names[int(cls)])

                fps = 1/(t2-t1) if (t2-t1)>0 else 0
                cv2.putText(im0, f"FPS: {fps:.2f}", (20,40),
                            cv2.FONT_HERSHEY_SIMPLEX,1,(0,0,255),2)

                cv2.imshow("Traffic Detection", im0)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    cleanup()
                    return

    except KeyboardInterrupt:
        pass
    finally:
        cleanup()

    print("Detection finished.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()

    parser.add_argument('--weights', type=str, default='../Model/weights/best.pt')
    parser.add_argument('--source', type=str, default='0')
    parser.add_argument('--img-size', type=int, default=640)
    parser.add_argument('--conf-thres', type=float, default=0.50)
    parser.add_argument('--iou-thres', type=float, default=0.45)
    parser.add_argument('--device', default='')
    parser.add_argument('--language-choice', type=int, default=0)

    parser.add_argument('--name', default='run')
    parser.add_argument('--exist-ok', action='store_true')

    opt = parser.parse_args()
    print(opt)

    with torch.no_grad():
        detect(opt)