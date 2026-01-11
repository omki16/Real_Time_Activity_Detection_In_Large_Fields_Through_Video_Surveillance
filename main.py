import cv2
import numpy as np
import time
import pywhatkit
import pyautogui
from pynput.keyboard import Key, Controller
import os
import threading

SEND_MESSAGE = True  # Set to True to enable WhatsApp notifications
RECORD_SECONDS = 10  # Duration of recording after detecting activity
FRAME_RATE = 20.0  # Frame rate for the recording

CLASS_NAMES = {
    3: "Bird",
    10: "Cow",
    13: "Horse",
    15: "Person",
    17: "Sheep"
}

# Ensure recordings folder exists
if not os.path.exists("recordings"):
    os.makedirs("recordings")

def load_model():
    current_dir = os.getcwd()
    models_folder = os.path.join(current_dir, 'models')
    prototxt_path = os.path.join(models_folder, 'MobileNetSSD_deploy.prototxt')
    model_path = os.path.join(models_folder, 'MobileNetSSD_deploy.caffemodel')

    if not (os.path.exists(prototxt_path) and os.path.exists(model_path)):
        raise FileNotFoundError("Model files not found. Check the 'models' directory.")

    net = cv2.dnn.readNetFromCaffe(prototxt_path, model_path)
    return net

def detect_activity(image, net, confidence_threshold=0.6):
    (h, w) = image.shape[:2]
    blob = cv2.dnn.blobFromImage(cv2.resize(image, (300, 300)), 0.007843, (300, 300), 127.5)
    net.setInput(blob)
    detections = net.forward()
    
    boxes = []
    detected_classes = []

    for i in range(detections.shape[2]):
        confidence = detections[0, 0, i, 2]
        if confidence > confidence_threshold:
            class_id = int(detections[0, 0, i, 1])
            if class_id in CLASS_NAMES:
                box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
                boxes.append((class_id, box.astype("int")))
                detected_classes.append(CLASS_NAMES[class_id])

    return boxes, detected_classes

def send_whatsapp_message(msg, frame):
    try:
        frame_path = "detected_frame.jpg"
        cv2.imwrite(frame_path, frame)

        pywhatkit.sendwhats_image(
            receiver="+919119408510",
            img_path=frame_path,
            caption=msg,
            wait_time=10,  # Moderate wait time
            tab_close=True,
            close_time=10
        )

        # Wait until WhatsApp loads the image properly
        max_wait_time = 60  # Maximum time to wait for the "Send" button
        waited = 0
        while waited < max_wait_time:
            send_button = pyautogui.locateOnScreen("send_button.png", confidence=0.8)
            if send_button:
                print("Send button detected! Sending message.")
                break
            time.sleep(2)
            waited += 2

        # Simulate pressing Enter to send the message
        keyboard = Controller()
        keyboard.press(Key.enter)
        keyboard.release(Key.enter)

        print("WhatsApp message sent successfully!")
        os.remove(frame_path)  # Clean up

        return True

    except Exception as e:
        print("Error sending message:", str(e))
        return False


def send_message_thread(msg, frame):
    threading.Thread(target=send_whatsapp_message, args=(msg, frame)).start()

def record_video(video_capture, output_filename, duration=RECORD_SECONDS):
    fourcc = cv2.VideoWriter_fourcc(*'XVID')
    frame_width = int(video_capture.get(3))
    frame_height = int(video_capture.get(4))

    output_path = os.path.join("recordings", output_filename)
    out = cv2.VideoWriter(output_path, fourcc, FRAME_RATE, (frame_width, frame_height))

    start_time = time.time()
    while time.time() - start_time < duration:
        ret, frame = video_capture.read()
        if not ret:
            break
        out.write(frame)

    out.release()
    print(f"Recording saved: {output_path}")

def record_video_thread(video_capture):
    timestamp = time.strftime("%Y%m%d-%H%M%S")
    video_filename = f"activity_{timestamp}.avi"
    threading.Thread(target=record_video, args=(video_capture, video_filename)).start()

def main():
    net = load_model()
    video_capture = cv2.VideoCapture(0)

    message_sent = False
    recording_started = False
    first_frame_with_activity = None

    cv2.namedWindow("Detection")

    while True:
        ret, frame = video_capture.read()
        if not ret:
            break

        detected_boxes, detected_classes = detect_activity(frame, net)

        if detected_boxes:
            for class_id, box in detected_boxes:
                (startX, startY, endX, endY) = box
                cv2.rectangle(frame, (startX, startY), (endX, endY), (0, 255, 0), 2)

            message = ", ".join(detected_classes) + " detected!"
            if first_frame_with_activity is None:
                first_frame_with_activity = frame.copy()

            # Start recording if not already started
            if not recording_started:
                record_video_thread(video_capture)
                recording_started = True

        else:
            message = "No Activity Detected"

        cv2.putText(frame, message, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.imshow("Detection", frame)

        # Send WhatsApp message
        if SEND_MESSAGE and first_frame_with_activity is not None and not message_sent:
            send_message_thread(message, first_frame_with_activity)
            message_sent = True  # Prevents multiple messages

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    video_capture.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
