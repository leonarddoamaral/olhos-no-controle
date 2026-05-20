import mediapipe as mp
import cv2
import pyautogui as pt

altura, largura = pt.size()
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=False, 
    max_num_faces=1, 
    refine_landmarks=True, 
    min_detection_confidence=0.5
)

mp_drawing = mp.solutions.drawing_utils


cap = cv2.VideoCapture(1)

while True:
    verificador, frame = cap.read()
    if not verificador: 
        break
        
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = face_mesh.process(rgb_frame)
    
    if result.multi_face_landmarks:
        for face_landmarks in result.multi_face_landmarks:
             mp_drawing.draw_landmarks(
                image=frame,
                landmark_list=face_landmarks,
                connections=mp_face_mesh.FACEMESH_IRISES,
    
                landmark_drawing_spec=None, 
                connection_drawing_spec=mp_drawing.DrawingSpec(color=(0,255,0), thickness=1, circle_radius=1)
            )
        canto_esquerdo_olho = face_landmarks.landmark[362]  
        canto_direito_olho = face_landmarks.landmark[263]   
        iris_centro = face_landmarks.landmark[473]        

        largura_do_olho = canto_direito_olho.x - canto_esquerdo_olho.x

        olho_posicao_relativa_x = (iris_centro.x - canto_esquerdo_olho.x) / largura_do_olho

        MIN_OLHO, MAX_OLHO = 0.38, 0.62 

        mouse_x = int(((olho_posicao_relativa_x - MIN_OLHO) / (MAX_OLHO - MIN_OLHO)) * largura)
        pt.moveTo(mouse_x, altura/2)
    
    cv2.imshow("Tela", frame)

    if cv2.waitKey(30) == 27:
        break
    

cap.release()