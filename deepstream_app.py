"""DeepStream RTSP vehicle pipeline with tracked line-crossing events.
Run only inside an NVIDIA DeepStream Python environment with pyds installed."""
import os, sys, time, queue, threading, json, urllib.request
from collections import defaultdict
import gi
gi.require_version('Gst', '1.0')
from gi.repository import Gst, GLib
import pyds
import numpy as np
import cv2

RTSP_URI = os.getenv('RTSP_URI', 'rtsp://127.0.0.1:8554/traffic')
API_URL = os.getenv('API_URL', 'http://127.0.0.1:8000/api/events')
PGIE_CONFIG = os.getenv('PGIE_CONFIG', 'config/pgie_config.txt')
SGIE_CONFIG = os.getenv('SGIE_CONFIG', 'config/sgie_color_config.txt')
TRACKER_CONFIG = os.getenv('TRACKER_CONFIG', 'config/tracker_config.yml')
LINE_Y = float(os.getenv('LINE_Y', '0.55'))  # normalized horizontal counting line
CAMERA_ID = os.getenv('CAMERA_ID', 'camera-01')
USE_SGIE = os.getenv('USE_SGIE', '0') == '1'

# COCO class IDs when using a COCO-trained YOLO detector. For TrafficCamNet,
# adjust this mapping to the exact class order in its labels file.
VEHICLE_CLASSES = {2: 'car', 3: 'motorcycle', 5: 'bus', 7: 'truck'}

# Keep HTTP/database I/O off the GStreamer streaming thread.
event_queue = queue.Queue(maxsize=1000)
previous_y = {}
counted_ids = set()

def post_worker():
    while True:
        event = event_queue.get()
        if event is None: break
        try:
            req = urllib.request.Request(API_URL, data=json.dumps(event).encode(),
                headers={'Content-Type': 'application/json'}, method='POST')
            urllib.request.urlopen(req, timeout=3).read()
        except Exception as exc:
            print(f'[WARN] event persistence failed: {exc}', flush=True)
        finally: event_queue.task_done()

threading.Thread(target=post_worker, daemon=True).start()

def classify_color(frame, rect):
    """Fallback colour attribute from the tracked vehicle crop (HSV heuristic)."""
    h, w = frame.shape[:2]
    x1, y1 = max(0, int(rect.left)), max(0, int(rect.top))
    x2, y2 = min(w, int(rect.left + rect.width)), min(h, int(rect.top + rect.height))
    if x2 <= x1 or y2 <= y1: return 'unknown'
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0: return 'unknown'
    hsv = cv2.cvtColor(crop, cv2.COLOR_RGBA2BGR)
    hsv = cv2.cvtColor(hsv, cv2.COLOR_BGR2HSV)
    hch, sch, vch = [float(x) for x in cv2.mean(hsv)[:3]]
    if vch < 65: return 'black'
    if sch < 35 and vch > 190: return 'white'
    if sch < 45: return 'gray' if vch < 170 else 'silver'
    if hch < 10 or hch > 170: return 'red'
    if 90 < hch < 135: return 'blue'
    if 35 < hch < 85: return 'green'
    return 'unknown'

def classifier_color(obj):
    """Read the secondary classifier label attached to NvDsObjectMeta, if present."""
    try:
        classifier_list = obj.classifier_meta_list
        while classifier_list:
            classifier_meta = pyds.NvDsClassifierMeta.cast(classifier_list.data)
            label_list = classifier_meta.label_info_list
            while label_list:
                label = pyds.NvDsLabelInfo.cast(label_list.data)
                name = (label.result_label or '').strip().lower()
                if name in {'white','black','silver','gray','grey','red','blue','green','yellow','brown'}:
                    return 'gray' if name == 'grey' else name
                try: label_list = label_list.next
                except StopIteration: break
            try: classifier_list = classifier_list.next
            except StopIteration: break
    except Exception: pass
    return None

def tracker_probe(pad, info, _user_data):
    gst_buffer = info.get_buffer()
    if not gst_buffer: return Gst.PadProbeReturn.OK
    batch_meta = pyds.gst_buffer_get_nvds_batch_meta(hash(gst_buffer))
    frame_list = batch_meta.frame_meta_list
    while frame_list:
        try: frame_meta = pyds.NvDsFrameMeta.cast(frame_list.data)
        except StopIteration: break
        # Surface access is supported in the DeepStream Python sample environment.
        try:
            surface = pyds.get_nvds_buf_surface(hash(gst_buffer), frame_meta.batch_id)
            frame = np.array(surface, copy=True, order='C')
        except Exception:
            frame = None
        h = int(frame_meta.source_frame_height)
        line = int(h * LINE_Y)
        obj_list = frame_meta.obj_meta_list
        while obj_list:
            try: obj = pyds.NvDsObjectMeta.cast(obj_list.data)
            except StopIteration: break
            class_id = int(obj.class_id)
            tracker_id = int(obj.object_id)
            if class_id in VEHICLE_CLASSES and tracker_id != 0xffffffffffffffff:
                center_y = float(obj.rect_params.top + obj.rect_params.height / 2)
                old_y = previous_y.get(tracker_id)
                # Count once per tracker ID on a top-to-bottom or bottom-to-top crossing.
                crossed = old_y is not None and ((old_y < line <= center_y) or (old_y > line >= center_y))
                if crossed and tracker_id not in counted_ids:
                    direction = 'down' if center_y > old_y else 'up'
                    color = classifier_color(obj) if USE_SGIE else None
                    if not color: color = classify_color(frame, obj.rect_params) if frame is not None else 'unknown'
                    confidence = float(obj.confidence)
                    payload = {'vehicle_id': str(tracker_id), 'vehicle_type': VEHICLE_CLASSES[class_id],
                        'color': color, 'direction': direction, 'confidence': max(0.0, min(1.0, confidence)),
                        'camera_id': CAMERA_ID}
                    try: event_queue.put_nowait(payload)
                    except queue.Full: print('[WARN] event queue full; dropping event', flush=True)
                    counted_ids.add(tracker_id)
                    print('[CROSSING]', payload, flush=True)
                previous_y[tracker_id] = center_y
            try: obj_list = obj_list.next
            except StopIteration: break
        # Draw the counting line on the output frame when OSD is enabled.
        try: frame_list = frame_list.next
        except StopIteration: break
    return Gst.PadProbeReturn.OK

def make_pipeline():
    pipeline = Gst.Pipeline.new('vehicle-analytics-pipeline')
    source = Gst.ElementFactory.make('uridecodebin', 'rtsp-source')
    mux = Gst.ElementFactory.make('nvstreammux', 'stream-muxer')
    pgie = Gst.ElementFactory.make('nvinfer', 'primary-detector')
    tracker = Gst.ElementFactory.make('nvtracker', 'multi-object-tracker')
    sgie = Gst.ElementFactory.make('nvinfer', 'vehicle-color-classifier') if USE_SGIE else None
    convert = Gst.ElementFactory.make('nvvideoconvert', 'converter')
    osd = Gst.ElementFactory.make('nvdsosd', 'onscreen-display')
    sink = Gst.ElementFactory.make('nveglglessink', 'display-sink')
    elements = [source, mux, pgie, tracker] + ([sgie] if sgie else []) + [convert, osd, sink]
    if any(x is None for x in elements): raise RuntimeError('Could not create one or more DeepStream GStreamer elements')
    source.set_property('uri', RTSP_URI)
    mux.set_property('width', 1280); mux.set_property('height', 720)
    mux.set_property('batch-size', 1); mux.set_property('batched-push-timeout', 40000)
    pgie.set_property('config-file-path', PGIE_CONFIG)
    tracker.set_property('ll-lib-file', '/opt/nvidia/deepstream/deepstream/lib/libnvds_nvmultiobjecttracker.so')
    tracker.set_property('ll-config-file', TRACKER_CONFIG)
    tracker.set_property('tracker-width', 640); tracker.set_property('tracker-height', 384)
    if sgie: sgie.set_property('config-file-path', SGIE_CONFIG)
    sink.set_property('sync', False)
    for element in elements: pipeline.add(element)

    def on_decode_pad(_src, pad):
        caps = pad.get_current_caps() or pad.query_caps(None)
        if caps and caps.to_string().startswith('video/'):
            sinkpad = mux.get_request_pad('sink_0')
            if not sinkpad.is_linked(): pad.link(sinkpad)
    source.connect('pad-added', on_decode_pad)
    chain = [mux, pgie, tracker] + ([sgie] if sgie else []) + [convert, osd, sink]
    for left, right in zip(chain, chain[1:]):
        if not left.link(right): raise RuntimeError(f'Failed to link {left.name} -> {right.name}')
    tracker.get_static_pad('src').add_probe(Gst.PadProbeType.BUFFER, tracker_probe, None)
    return pipeline

def main():
    if not os.path.exists(PGIE_CONFIG): raise FileNotFoundError(PGIE_CONFIG)
    Gst.init(None)
    pipeline = make_pipeline()
    loop = GLib.MainLoop()
    bus = pipeline.get_bus(); bus.add_signal_watch()
    def on_message(_bus, message):
        if message.type == Gst.MessageType.ERROR:
            err, debug = message.parse_error(); print('[GST ERROR]', err, debug); loop.quit()
        elif message.type == Gst.MessageType.EOS: print('End of stream'); loop.quit()
    bus.connect('message', on_message)
    print(f'Starting DeepStream: {RTSP_URI}; line y={LINE_Y}; SGIE={USE_SGIE}')
    pipeline.set_state(Gst.State.PLAYING)
    try: loop.run()
    except KeyboardInterrupt: pass
    finally:
        pipeline.set_state(Gst.State.NULL)
        event_queue.put(None)

if __name__ == '__main__': main()
