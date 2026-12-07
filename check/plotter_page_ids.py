"""Random printed page codes and conservative Tesseract matching."""
import csv
import re
import secrets
import shutil
import subprocess

CODE_BOX_MM=(115,5,67,14)


def check_digit(payload):
    if not re.fullmatch(r'[0-9]{8}',payload):raise ValueError('Expected eight ASCII digits')
    total=0
    for i,c in enumerate(reversed(payload)):
        n=int(c)*(2 if i%2==0 else 1)
        total+=n//10+n%10
    return str((-total)%10)


def valid(code):
    return bool(re.fullmatch(r'[0-9]{9}',code)) and code[-1]==check_digit(code[:-1])


def generate_codes(page_ids):
    result={}
    for page in page_ids:
        for _ in range(100000):
            payload=str(secrets.randbelow(90000000)+10000000)
            code=payload+check_digit(payload)
            if all(sum(a!=b for a,b in zip(code,old))>=3 for old in result.values()):break
        else:raise ValueError('Could not generate sufficiently separated codes')
        result[page]=code
    return result


def match_code(code,mapping):
    # No nearest-neighbor guessing, whitespace stripping or O->0 conversion.
    if not valid(code):raise ValueError('Page code has invalid length/digits/checksum')
    matches=[page for page,value in mapping.items() if value==code]
    if len(matches)!=1:raise ValueError('Page code not uniquely present in this export')
    return matches[0]


def recognize(image,dpi,mapping,executable='tesseract'):
    import io
    from PIL import ImageOps
    binary=shutil.which(executable)
    if not binary:raise RuntimeError('Tesseract not found; install it or pass --tesseract /path/to/tesseract')
    x,y,w,h=CODE_BOX_MM;ppm=dpi/25.4
    crop=image.crop((round(x*ppm),round(y*ppm),round((x+w)*ppm),round((y+h)*ppm)))
    gray=ImageOps.autocontrast(crop.convert('L'))
    gray=gray.resize((gray.width*2,gray.height*2))
    buffer=io.BytesIO();gray.save(buffer,format='PNG')
    result=subprocess.run([binary,'stdin','stdout','--psm','8','-l','eng','-c','tessedit_char_whitelist=0123456789','tsv'],input=buffer.getvalue(),stdout=subprocess.PIPE,stderr=subprocess.PIPE,check=True,timeout=30)
    import io as stringio
    words=[r for r in csv.DictReader(stringio.StringIO(result.stdout.decode()),delimiter='\t') if r['text'].strip()]
    if len(words)!=1:raise ValueError('OCR did not return one unambiguous page code')
    code=words[0]['text'];confidence=float(words[0]['conf'])
    # Digits-only whitelist can produce zero confidence even for correct text.
    # The acceptance checks are checksum and unique exact membership, not this score.
    page=match_code(code,mapping)
    return page,{'method':'Tesseract digits-only exact match with Luhn check','code':code,'confidence':confidence,'crop_box_mm':CODE_BOX_MM},crop


def code_strokes(code):
    """Outlined ordinary digits as closed pen paths, no SVG text/fill dependency."""
    import cv2 as cv
    import numpy as np
    font=cv.FONT_HERSHEY_SIMPLEX
    (width,height),baseline=cv.getTextSize(code,font,4,3)
    bitmap=np.zeros((height+baseline+20,width+20),np.uint8)
    cv.putText(bitmap,code,(10,height+10),font,4,255,3,cv.LINE_8)
    contours,_=cv.findContours(bitmap,cv.RETR_LIST,cv.CHAIN_APPROX_SIMPLE)
    runs=[c.reshape(-1,2).astype(float) for c in contours if len(c)>=3]
    xy=np.concatenate(runs);lo=xy.min(0);hi=xy.max(0)
    scale=min(52/(hi[0]-lo[0]),7/(hi[1]-lo[1]))
    origin=np.array([148.5-(hi[0]-lo[0])*scale/2,7.0])
    return [np.vstack([r,r[:1]])*scale-lo*scale+origin for r in runs]


def write_print_template(pdf,svg):
    """Identical preprint for every sheet: only Marco's four ArUco marks."""
    import cv2 as cv
    from reportlab.pdfgen.canvas import Canvas
    from reportlab.lib.units import mm
    from xml.etree import ElementTree as ET
    canvas=Canvas(str(pdf),pagesize=(297*mm,210*mm))
    root=ET.Element('svg',xmlns='http://www.w3.org/2000/svg',width='297mm',height='210mm',viewBox='0 0 297 210')
    dictionary=cv.aruco.getPredefinedDictionary(cv.aruco.DICT_4X4_50)
    for i,(x,y) in enumerate([(8,8),(279,8),(8,192),(279,192)]):
        bits=cv.aruco.generateImageMarker(dictionary,i,6)
        for r in range(6):
            for col in range(6):
                if bits[r,col]==0:
                    xx,yy=x+col*10/6,y+r*10/6
                    canvas.rect(xx*mm,(210-yy-10/6)*mm,10/6*mm,10/6*mm,stroke=0,fill=1)
                    ET.SubElement(root,'rect',x=str(xx),y=str(yy),width=str(10/6),height=str(10/6),fill='black')
    canvas.showPage();canvas.save();svg.write_text(ET.tostring(root,encoding='unicode'))
