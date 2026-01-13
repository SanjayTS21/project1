import cv2

# 1. Load the pre-trained Haar Cascade model for face detection
face_cascade = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')

# 2. Initialize the webcam (0 is usually the default camera)
cap = cv2.VideoCapture(0)

print("Press 'q' to exit the program")

while True:
    # Capture frame-by-frame
    ret, frame = cap.read()
    
    # 3. Convert to grayscale (Haar Cascades work better in gray)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    # 4. Detect faces
    # scaleFactor: how much the image size is reduced at each image scale
    # minNeighbors: how many neighbors each candidate rectangle should have to retain it
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)
    
    # 5. Draw a rectangle around the detected faces
    for (x, y, w, h) in faces:
        # cv2.rectangle(image, start_point, end_point, color_bgr, thickness)
        cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
        cv2.putText(frame, 'Face Detected', (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 0), 2)

    # Display the resulting frame
    cv2.imshow('Real-Time Face Detection', frame)
    
    # Stop if 'q' is pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release the capture and close windows
cap.release()
cv2.destroyAllWindows()
