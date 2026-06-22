import cv2
import numpy as np
import os

haarfile = r"C:\Users\Hiroki\Desktop\Open CV\Capstone project\haarcascade_frontalface_default.xml"
datasets = r"C:\Users\Hiroki\Desktop\Open CV\Capstone project\datasets"

(images,labels,names,id) = ([],[],{},0)

for (subdirs,dirs,files) in os.walk(datasets):
    for subdir in dirs:
        names[id] = subdir
        subjectpath = os.path.join(datasets,subdir)

        for filename in os.listdir(subjectpath):
            path = subjectpath + "/" + filename
            images.append(cv2.imread(path,0))
            labels.append(int(id))
    
        id = id + 1

(images,labels) = [np.array(lis) for lis in [images,labels]]

(width,height) = (130,100)

recogniser = cv2.face.LBPHFaceRecognizer_create()
recogniser.train(images,labels)

face_cascade = cv2.CascadeClassifier(haarfile)

webcam = cv2.VideoCapture(0)

count = 0

while True:
    ret, im = webcam.read()
    gray = cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray,1.3,5)

    for (x,y,w,h) in faces:
        face = gray[y:y+h,x:x+w]
        face_resize = cv2.resize(face,(width,height))
        prediction = recogniser.predict(face_resize)

        if prediction[1] < 80:
            label = "Known"
            color = (0,255,0)
        else:
            label = "Unknown"
            color = (0,0,255)

            cv2.imwrite(f"unknown/unknown_{count}.jpg", face)
            count += 1
        
        cv2.rectangle(im,(x,y),(x+w,y+h),color,2)
        cv2.putText(im,label,(x,y-10),cv2.FONT_HERSHEY_COMPLEX,1,color,2)

    cv2.imshow("output",im)
    key = cv2.waitKey(10)
    if key == 27:
        break