import cv2 as cv
import numpy as np
import matplotlib.pyplot as plt
import os

def calulating_velocity(filename):
    
    cap = cv.VideoCapture(filename)
    
    # cv.namedWindow('frame',cv.WINDOW_NORMAL)
    # cv.resizeWindow('frame', 1920//2, 1080//2)
    # cv.namedWindow('frame_threshold', cv.WINDOW_NORMAL)
    # cv.resizeWindow('frame_threshold', 1920//2, 1080//2)
    
    fps=cap.get(5)
    
    all_centers = [] # centroids for all video frames. frame-rod-coordinate
    
    while True:
        ret, frame= cap.read()
        if not ret:
            break
        
        frame_grey = cv.cvtColor(frame, cv.COLOR_BGR2GRAY) # I will change BGR2HSV to BGR2Grey since it is uni colour
        frame_threshold = cv.inRange(frame_grey, 35, 255) # based on brightness only
    
        contours,hierarchy = cv.findContours(frame_threshold, 0, 2) # zero choosen to detect only yhe countor
        
        frame_centers = [] # centroids from one frame sorted
        #print (frame_centers)
        for contour in contours:
            moment = cv.moments(contour)
            if moment['m00'] == 0:
                continue
            cx = (moment['m10']/moment['m00']) # using integer is not accurate => OpenCV lib needs integer pixel location e.g. drawing circle below
            cy = (moment['m01']/moment['m00'])
            frame_centers.append((cx,cy))
            cv.circle(frame, (int(cx), int(cy)), 1, (0, 0, 255), -1)
            #print(cx,cy)
        frame_centers.sort(key=lambda center: center[0]) # sorting each item in the
        
        for index, (cx, cy) in enumerate(frame_centers): # drawing indacting right indicies
            
            cv.putText(frame, str(index), (int(cx)-25, int(cy)-25), cv.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
    
        all_centers.append(frame_centers)                # list based on x pixel
                                                       # coordinate from left to right
        # cv.imshow('frame', frame)
        # cv.imshow('frame_threshold', frame_threshold)
    
        # if cv.waitKey(1) == ord('q'): # 0 if frame by frame need to be checked
        #     break
    cap.release()
    cv.destroyAllWindows()
    
    centroids = np.array(all_centers, dtype=object) # sub-lists have different lengths so object type needed
    #centroids = all_centers
    frames_teller = np.arange(0,len(centroids))
    time_frame = frames_teller/fps
    
    y_coodinates = []
    y1_coodinates = []
    for i in range(len(centroids)): # position vs time
        y = centroids [i][35][1]     #-1/2
        y_coodinates.append(y)
        y1 = centroids [i][37][1]    #+1/2
        y1_coodinates.append(y1)
    #print(y_coodinates)
    
    # screenshot_1 = []
    # screenshot_2 = []
    # rod_indices = []
    
    # for j in range(len(centroids[0])): # position vs rod number
    #     y_rods_1 = centroids [100][j][1]    #260
    #     y_rods_2 = centroids [105][j][1]    #265
    #     screenshot_1.append(y_rods_1)
    #     screenshot_2.append(y_rods_2)
    #     rod_indices.append(j)
    
    # Calculation Part
    
    y_index = y_coodinates.index(min(y_coodinates)) # min not max bc pixels incease from top to buttom
    y1_index = y1_coodinates.index(min(y1_coodinates))
    dt = time_frame[y1_index]-time_frame[y_index]
    dx = 2.5*10**-2#(37-35)*0.0127
    v=dx/dt
    #print(v)
    
    # uncer which i am uncert about
    u_dx = 0.001  # assumed uncertainty in dx
    u_dt = 1 / fps  # assumed uncertainty in dt 

    u_v = np.sqrt((u_dx / dt)**2+(dx * u_dt / dt**2)**2) # calculus approach see notebook
    
    
    # fig = plt.figure()
    # plt.subplot(2,2,1)
    # plt.plot(time_frame, y_coodinates,'.' )
    # plt.subplot(2,2,2)
    # plt.plot(time_frame, y1_coodinates,'.')
    # plt.xlabel('time (s)')
    
    # plt.subplot(2,2,3)
    # plt.plot(rod_indices, screenshot_1, '.', label = 100/fps)
    # plt.plot(rod_indices, screenshot_2, '.', label = 105/fps)
    # plt.xlabel('n rods')
    
    # fig.supylabel('centoid y coordinate (pixel)')
    # plt.legend()
    # for ax in fig.axes:
    #     ax.invert_yaxis()
    # plt.show()
    
    return v, u_v

v_lr = []
u_v_lr = []


for filename in os.listdir('LR'): # to loop over all files
    v, u_v = calulating_velocity('LR/' + filename) # I am working in different directory
    v_lr.append(v)
    u_v_lr.append(u_v)
v_lr_avg = np.average(v_lr)
v_lr_std = np.std(v_lr, ddof=1)
v_lr_uncer = v_lr_std/np.sqrt(len(v_lr)) # uncer of repeated trials

v_sr = []  
u_v_sr = []


for filename in os.listdir('SR'):
    v, u_v = calulating_velocity('SR/' + filename) # I am working in different directory
    # check with print bc it turns out os lib does not go with order
#    print(filename, v) # S5WB.mov 3.0000000000000107 outlier 
    v_sr.append(v)
    u_v_sr.append(u_v)
v_sr_avg = np.average(v_sr)
v_sr_std = np.std(v_sr, ddof=1)
v_sr_uncer = v_sr_std/np.sqrt(len(v_sr)) 

# Another Try with uncerta

u_lr = np.sqrt(np.sum(np.array(u_v_lr)**2)) / len(u_v_lr) # sqru sum indvidual ^2/ total tries
u_sr = np.sqrt(np.sum(np.array(u_v_sr)**2)) / len(u_v_sr)
