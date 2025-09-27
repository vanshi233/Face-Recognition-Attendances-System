# basics.py - Updated Version
import cv2
import face_recognition
import os
import numpy as np

# ---------- Absolute paths ----------
KNOWN_PATH = r"C:\Users\Vanshika\New folder\Face-Recognition-Attendance-System\ImagesBasic"
TEST_PATH = r"C:\Users\Vanshika\New folder\Face-Recognition-Attendance-System\TestImages"

# ---------- Check files ----------
print("Known images found:", os.listdir(KNOWN_PATH))
print("Test images found:", os.listdir(TEST_PATH))

# ---------- Load and encode known images ----------
images = []
classNames = []

for file in os.listdir(KNOWN_PATH):
    img = face_recognition.load_image_file(os.path.join(KNOWN_PATH, file))
    images.append(img)
    classNames.append(os.path.splitext(file)[0])

encodeListKnown = []
for idx, img in enumerate(images):
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    encodes = face_recognition.face_encodings(img_rgb)
    if encodes:
        encodeListKnown.append(encodes[0])
    else:
        print(f"No face found in {classNames[idx]}")

print("Known faces encoded:", classNames)

# ---------- Test multiple images ----------
for testFile in os.listdir(TEST_PATH):
    imgTest = face_recognition.load_image_file(os.path.join(TEST_PATH, testFile))
    imgTest = cv2.cvtColor(imgTest, cv2.COLOR_BGR2RGB)

    # Detect faces in the test image
    facesCurFrame = face_recognition.face_locations(imgTest)
    encodesCurFrame = face_recognition.face_encodings(imgTest, facesCurFrame)

    print(f"{testFile} - Faces found: {len(facesCurFrame)}")

    for encodeFace, faceLoc in zip(encodesCurFrame, facesCurFrame):
        results = face_recognition.compare_faces(encodeListKnown, encodeFace, tolerance=0.65)
        faceDis = face_recognition.face_distance(encodeListKnown, encodeFace)

        y1, x2, y2, x1 = faceLoc

        if True in results:
            matchIndex = np.argmin(faceDis)
            name = classNames[matchIndex]

            # Draw rectangle and show Present
            cv2.rectangle(imgTest, (x1, y1), (x2, y2), (0,255,0), 2)
            cv2.rectangle(imgTest, (x1, y2-35), (x2, y2), (0,255,0), cv2.FILLED)
            cv2.putText(imgTest, f'{name} - Present', (x1+6, y2-6),
                        cv2.FONT_HERSHEY_COMPLEX, 0.8, (255,255,255), 2)

            print(f"{testFile} --> Matched with {name}, Distance: {round(faceDis[matchIndex],2)}")
        else:
            # Unknown face
            cv2.rectangle(imgTest, (x1, y1), (x2, y2), (0,0,255), 2)
            cv2.rectangle(imgTest, (x1, y2-35), (x2, y2), (0,0,255), cv2.FILLED)
            cv2.putText(imgTest, "Unknown", (x1+6, y2-6), cv2.FONT_HERSHEY_COMPLEX, 0.8, (255,255,255), 2)
            print(f"{testFile} --> No match found")

    # Show the test image with rectangles
    cv2.imshow(testFile, imgTest)
    cv2.waitKey(0)
    cv2.destroyAllWindows()





