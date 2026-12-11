import cv2

def preprocess_img(img):
    gray_image = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    img8 = cv2.GaussianBlur(img, (5, 5), 0)


def MPG(img):
    pass