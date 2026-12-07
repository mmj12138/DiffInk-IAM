from reportlab.pdfgen import canvas
from reportlab.lib.units import mm
from register import W,H,S,POSITIONS,DICT,cv
c=canvas.Canvas('A4_ArUco_Produktion_Quer.pdf',pagesize=(W*mm,H*mm))
for i,(x,y) in enumerate(POSITIONS):
    bits=cv.aruco.generateImageMarker(DICT,i,6)
    for r in range(6):
        for col in range(6):
            if bits[r,col]==0: c.rect((x+col*S/6)*mm,(H-y-(r+1)*S/6)*mm,S/6*mm,S/6*mm,stroke=0,fill=1)
c.showPage(); c.save()
