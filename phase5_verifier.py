"""
SCALE-CORRECTED PIPELINE
=========================
Fix: YOLO ne scaled image pe detect kiya (scale_used: 2.0)
     Coordinates ko original image size pe wapas convert karna hai

Formula: original_x = yolo_x / scale_used
"""

import json
import pickle
import numpy as np
import os
import cv2
from sklearn.metrics.pairwise import cosine_similarity

# ══════════════════════════════════════════════════════════════════════
# ❗ CONFIGURE
# ══════════════════════════════════════════════════════════════════════
JSON_FILE     = "raw_detections_with_vectors.json"
PKL_FILE      = "vector_database_final.pkl"
IMAGES_FOLDER = r"C:\Users\Yolo1\PDF-Extract-Kit\preprocessed_enhanced"
OUTPUT_JSON   = "pipeline_scale_fixed.json"
OUTPUT_FOLDER = "visualized_scale_fixed"

FINAL_THRESHOLD = 0.45
WBF_IOU         = 0.45

W_YOLO    = 0.40
W_CLASS   = 0.35
W_VECTOR  = 0.10
W_SPATIAL = 0.05

COLOR_DETECTED = (0, 200, 0)
COLOR_REJECTED = (0, 0, 220)
COLOR_SPATIAL  = (0, 165, 255)
FONT = cv2.FONT_HERSHEY_SIMPLEX

# ══════════════════════════════════════════════════════════════════════
# CLASS MAPPING — YOLO class → PKL label
# ══════════════════════════════════════════════════════════════════════
YOLO_TO_PKL_MAP = {
    # ── Receptacles ──────────────────────────────────────────────────
    "Duplex Receptacle"              : "DUPLEX_RECEPTACLE_18_AFF_UNO",
    "Floor Mounted Duplex Receptacle": "CEILING_MOUNTED_DUPLEX_RECEPTACLE",
    "Quad Receptacle"                : "QUADRUPLEX_RECEPTACLE_7_18_AFF_UNO",
    "GFCI Receptacle"                : "GFCI_7_GROUND_FAULT_INTERRUPTER_RECEPTACLE_18_AFF_UNO",
    "Single Receptacle"              : "SINGLE_RECEPTACLE__18_AFF_UNO",
    "UPS Receptacle"                 : "OPTIONALIUPS_RECEPTACLE_18_AFF_UNO",
    "special outlet"                 : "DATA_OR_TELEPHONE_OUTLET",
    "Special Receptacle"             : "SPECIAL_PURPOSE_RECEPIACLE__18_AFh_UNO_Lb-OUR_DcCcDTACCCi_Doin_D_connCCTiON_7_OinnCD_cuidniCUcD",
    "Cable Television Outlet"        : "DATA_OR_TELEPHONE_OUTLET",

    # ── Switches & Controls ──────────────────────────────────────────
    "Wall Switch"                    : "WALL-MOUNTED_SWITCH_LETTER_INDICATES_TYPE_SINGLE_POLE",
    "Disconnect Switch"              : "SAFETY_SWITCH_POLES_NOTED_F_INDICATES_Ocd_07C_ONOtD",
    "Roll Up Door Push Button"       : "PUSH_BUTTON_STATION",

    # ── Panels & Boxes ───────────────────────────────────────────────
    "Power Panel"                    : "PANELBOARD_INDICATED_208120V",   # ✅ FIXED
    "Home Run Panel"                 : "PANELBOARD_INDICATED_208120V",
    "Junction Box"                   : "CEILING_MOUNT_JUNCTION_BOX",
    "Wall Junction Box"              : "WALL_MOUNT_JUNCTION_BOX_-_18_AFF_UNO_OR_CABINET_MOUNT_IUNCTION_Rox",
    "Ceiling Junction Box"           : "CEILING_MOUNT_JUNCTION_BOX",
    "Wall Junction Box"              : "WALL_MOUNT_JUNCTION_BOX_-_18_AFF_UNO_OR_CABINET_MOUNT_IUNCTION_Rox",

    # ── Sensors & Detectors ──────────────────────────────────────────
    "Occupancy Sensor"               : "CEILING-MOUNTED_OCCUPANCYIDAYLIGHT_HARVESTING_SENSOR_SEE_LIGHTING_PLAN_E30_FOR_FURTHER_DESCRIPTION",
    "Built in Occupancy Sensor"      : "CEILING-MOUNTED_OCCUPANCYIDAYLIGHT_HARVESTING_SENSOR_SEE_LIGHTING_PLAN_E30_FOR_FURTHER_DESCRIPTION",
    "Day Light Harvesting Sensor"    : "CEILING-MOUNTED_OCCUPANCYIDAYLIGHT_HARVESTING_SENSOR_SEE_LIGHTING_PLAN_E30_FOR_FURTHER_DESCRIPTION",
    "Smoke Detector"                 : "FIRE_ALARM_PANEL__ANNUNCIATOR_60_AFF",
    "Duct Somke Detector"            : "FIRE_ALARM_PANEL__ANNUNCIATOR_60_AFF",
    "Strobe Notification Device"     : "FIRE_ALARM_PANEL__ANNUNCIATOR_60_AFF",

    # ── Lighting ─────────────────────────────────────────────────────
    "Lightning Fixture"              : "2X4_LED_LAY-IN_LIGHTING_FIXTURE_SOLID_FILL_INDICATES_NIGHT_LIGHTING",
    "Emergency Lighting Fixtures"    : "EMERGENCY_LIGHT_BATTERY_BACK-UP_-_90_MIN",
    "Wall Mounted Exit Sign"         : "ILLUMINED_EXIT_SIGN__EMERGENCY_LIGHT_COMBO_WALL__CEILING",
    "Downlight"                      : "RECESSED_DOWNLIGHT_FIXTURE_SOLID_FILL_INDICATES_NIGHT_L",
    "Four Light Pole"                : "EXTERIOR_WALL_LIGHT__MOUNT_84_AFF_TO_TOP_OF_FIXTURE",
    "Exterior Light"                 : "EXTERIOR_WALL_LIGHT__MOUNT_84_AFF_TO_TOP_OF_FIXTURE",
    "Egress Head"                    : "EXTERIOR_REMOTE_EGRESS_HEAD",

    # ── Equipment ────────────────────────────────────────────────────
    "Motor"                          : "MOTOR_CONNECTION",
    "Transformer"                    : "TRANSFORMER",
    "Thermostat"                     : "THERMOSTAT",
    "Data Outlet"                    : "DATA_OR_TELEPHONE_OUTLET",
    "Disc Refreg"                    : "MOTOR_CONNECTION",   # closest match
    "Fire Alarm"                     : "FIRE_ALARM_PANEL__ANNUNCIATOR_60_AFF",
    "Ceiling Receptacle"             : "CEILING_MOUNTED_DUPLEX_RECEPTACLE",
    "LED Fixture"                    : "2X4_LED_LAY-IN_LIGHTING_FIXTURE_SOLID_FILL_INDICATES_NIGHT_LIGHTING",
}

def map_yolo_class(yolo_class, pkl_labels):
    if not yolo_class: return None, 0.0
    # Direct map
    if yolo_class in YOLO_TO_PKL_MAP:
        pkl_label = YOLO_TO_PKL_MAP[yolo_class]
        if pkl_label in pkl_labels:
            return pkl_label, 1.0
    # Fuzzy match
    yolo_words = yolo_class.upper().replace(' ','_').split('_')
    best_label, best_score = None, 0.0
    for pkl_label in pkl_labels:
        pkl_words = pkl_label.upper().split('_')
        matches = sum(1 for w in yolo_words if w in pkl_words and len(w)>2)
        score   = matches / max(len(yolo_words),1)
        if score > best_score:
            best_score = score; best_label = pkl_label
    if best_score >= 0.4: return best_label, best_score
    return None, 0.0


# ══════════════════════════════════════════════════════════════════════
# ✅ KEY FIX: SCALE CORRECTION
# ══════════════════════════════════════════════════════════════════════
def fix_coordinates(det, scale):
    """
    2 fixes in 1:

    Fix 1 — YOLO xywh format:
      YOLO stores CENTER x,y not top-left!
      x=500 (center) → top-left = 500 - w/2

    Fix 2 — Scale correction:
      YOLO detected on scaled image
      Divide by scale to get original coords

    Example:
      YOLO: cx=1582, cy=3230, w=162, h=317, scale=2.0
      Step1 (center→topleft): x=1582-81=1501, y=3230-158=3072
      Step2 (scale fix):      x=1501/2=750,   y=3072/2=1536
    """
    cx = det['x']
    cy = det['y']
    w  = det['w']
    h  = det['h']

    # Fix 1: center → top-left
    x = cx - w / 2
    y = cy - h / 2

    # Fix 2: scale correction
    if scale and scale != 1.0:
        x = x / scale
        y = y / scale
        w = w / scale
        h = h / scale

    return {
        **det,
        'x': max(0, x),
        'y': max(0, y),
        'w': w,
        'h': h,
    }


# ══════════════════════════════════════════════════════════════════════
# VECTOR MATCH
# ══════════════════════════════════════════════════════════════════════
def l2_normalize(vec):
    v = np.array(vec).flatten().astype(np.float32)
    v = np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0)
    n = np.linalg.norm(v)
    return v/n if n>0 else v

def vector_match(det, norm_db):
    if not det.get('vector'): return 'Unknown',0.0,[]
    jvec = l2_normalize(det['vector'])
    if np.all(jvec==0): return 'Unknown',0.0,[]
    scores={}
    for label,dvec in norm_db.items():
        try:
            s=float(cosine_similarity(jvec.reshape(1,-1),dvec.reshape(1,-1))[0][0])
            scores[label]=0.0 if (np.isnan(s) or np.isinf(s)) else s
        except: scores[label]=0.0
    if not scores: return 'Unknown',0.0,[]
    top3=sorted(scores.items(),key=lambda x:x[1],reverse=True)[:3]
    return top3[0][0],top3[0][1],top3


# ══════════════════════════════════════════════════════════════════════
# WBF
# ══════════════════════════════════════════════════════════════════════
def compute_iou(b1,b2):
    x1,y1,w1,h1=b1; x2,y2,w2,h2=b2
    ix=max(0,min(x1+w1,x2+w2)-max(x1,x2))
    iy=max(0,min(y1+h1,y2+h2)-max(y1,y2))
    inter=ix*iy; union=w1*h1+w2*h2-inter
    return inter/union if union>0 else 0.0

def wbf_merge(dets, iou_thr=0.45):
    if not dets: return []
    dets=sorted(dets,key=lambda d:d.get('conf',0),reverse=True)
    used=[False]*len(dets); merged=[]
    for i,det in enumerate(dets):
        if used[i]: continue
        grp=[det]; used[i]=True
        for j,oth in enumerate(dets):
            if used[j] or i==j: continue
            if compute_iou([det['x'],det['y'],det['w'],det['h']],
                           [oth['x'],oth['y'],oth['w'],oth['h']])>iou_thr:
                grp.append(oth); used[j]=True
        tc=sum(d.get('conf',1) for d in grp) or 1
        merged.append({
            'x':    sum(d['x']*d.get('conf',1) for d in grp)/tc,
            'y':    sum(d['y']*d.get('conf',1) for d in grp)/tc,
            'w':    sum(d['w']*d.get('conf',1) for d in grp)/tc,
            'h':    sum(d['h']*d.get('conf',1) for d in grp)/tc,
            'yolo_conf':    round(max(d.get('conf',0) for d in grp),4),
            'merged_count': len(grp),
            'vector':       grp[0].get('vector',None),
            'class':        grp[0].get('class',None),
        })
    return merged


# ══════════════════════════════════════════════════════════════════════
# SPATIAL
# ══════════════════════════════════════════════════════════════════════
def get_spatial_score(det, img_w, img_h):
    """
    Multi-level noise filter:

    Returns float score:
      1.0 = confirmed valid symbol
      0.5 = borderline (penalized but not rejected)
      0.0 = confirmed noise → final score heavily penalized

    Noise patterns observed:
      - Choti boxes (text/numbers) → w<20 or h<20
      - Thin boxes (lines/arrows)  → aspect ratio >5 or <0.2
      - Real symbols               → thodi rectangular (0.3 < ar < 4.0)
    """
    x, y, w, h  = det['x'], det['y'], det['w'], det['h']
    yolo_conf   = det.get('yolo_conf', 0.5)

    # ── Hard reject: definite noise ─────────────────────────────────
    if w < 12 or h < 12:
        return 0.0, f"Too small ({w:.0f}x{h:.0f})"

    if img_w and img_h:
        if w > img_w * 0.35 or h > img_h * 0.35:
            return 0.0, f"Too large ({w:.0f}x{h:.0f})"

    # ── Aspect ratio ────────────────────────────────────────────────
    if h > 0:
        ar = w / h
        # Hard reject: lines/arrows
        if ar > 5.0:
            return 0.0, f"Line/arrow (ar={ar:.1f})"
        if ar < 0.20:
            return 0.0, f"Line/arrow (ar={ar:.1f})"
        # Soft penalty: outside normal symbol range
        if ar > 4.0 or ar < 0.30:
            return 0.5, f"Borderline shape (ar={ar:.1f})"

    # ── Minimum area ────────────────────────────────────────────────
    if (w * h) < 300:
        return 0.0, f"Area too small ({w*h:.0f}px)"

    # ── Low YOLO confidence → soft penalty ──────────────────────────
    if yolo_conf < 0.25:
        return 0.5, f"Low YOLO conf ({yolo_conf:.2f})"

    # ── Location checks ─────────────────────────────────────────────
    if img_w and img_h:
        cx, cy = x + w/2, y + h/2
        if cy > img_h * 0.92:
            return 0.0, "Title block"
        if cx > img_w * 0.82 and cy < img_h * 0.25:
            return 0.0, "Legend area"
        if x < 3 or y < 3:
            return 0.0, "Border"
        if (x + w) > (img_w - 3):
            return 0.0, "Border R"

    return 1.0, "Valid"


# ══════════════════════════════════════════════════════════════════════
# DRAW
# ══════════════════════════════════════════════════════════════════════
def draw_det(img, det):
    x=int(det['x']); y=int(det['y']); w=int(det['w']); h=int(det['h'])
    label  = det.get('matched_label','Unknown')
    dec    = det.get('decision','REJECTED')
    sc     = det.get('scores',{})
    spatial= sc.get('spatial',1)
    fscore = sc.get('final',0)

    color = COLOR_DETECTED if dec=='DETECTED' and spatial==1 else \
            COLOR_SPATIAL  if dec=='DETECTED' and spatial==0 else \
            COLOR_REJECTED

    cv2.rectangle(img,(x,y),(x+w,y+h),color,2)
    text=f"{str(label)[:24]} {fscore:.2f}"
    (tw,th),_=cv2.getTextSize(text,FONT,0.38,1)
    ty=max(y-3,th+3)
    cv2.rectangle(img,(x,ty-th-3),(x+tw+2,ty+2),color,-1)
    cv2.putText(img,text,(x+1,ty),FONT,0.38,(255,255,255),1,cv2.LINE_AA)
    yolo_cls=det.get('yolo_class','')
    if yolo_cls:
        cv2.putText(img,f">{yolo_cls[:18]}",(x,y+h+10),FONT,0.28,(180,180,255),1,cv2.LINE_AA)
    return img

def find_img(name, folder):
    for c in [os.path.join(folder,name),
              os.path.join(folder,os.path.basename(name)),
              name, os.path.basename(name)]:
        if os.path.isfile(c): return c
    # Try without extension mismatch
    base = os.path.splitext(os.path.basename(name))[0]
    for ext in ['.jpg','.jpeg','.png']:
        p = os.path.join(folder, base+ext)
        if os.path.isfile(p): return p
    return None


# ══════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════
def main():
    print("🚀 SCALE-CORRECTED PIPELINE")
    print("="*65)

    with open(PKL_FILE,'rb') as f: database=pickle.load(f)
    with open(JSON_FILE,'r') as f: yolo_data=json.load(f)

    norm_db={k:l2_normalize(v) for k,v in database.items()}
    norm_db={k:v for k,v in norm_db.items() if not np.all(v==0)}
    pkl_labels=list(norm_db.keys())
    print(f"✅ PKL: {len(pkl_labels)} symbols")

    # Show YOLO classes + mapping
    yolo_classes=set()
    for img in yolo_data:
        for det in img.get('detections',[]):
            if det.get('class'): yolo_classes.add(det['class'])

    print(f"\n📋 YOLO Class → PKL Mapping:")
    unmapped=[]
    for yc in sorted(yolo_classes):
        mapped,score=map_yolo_class(yc,pkl_labels)
        status="✅" if mapped else "❌ NOT MAPPED"
        print(f"   {yc:30s} → {str(mapped)[:40]:40s} {status}")
        if not mapped: unmapped.append(yc)

    if unmapped:
        print(f"\n⚠️  Add these to YOLO_TO_PKL_MAP:\n   {unmapped}")

    os.makedirs(OUTPUT_FOLDER,exist_ok=True)
    stats={'raw':0,'wbf':0,'matched':0,'rejected':0,'sp_fail':0}
    all_results=[]; viz_ok=0

    print(f"\n🔄 Processing {len(yolo_data)} images...\n")

    for img_info in yolo_data:
        raw    = img_info.get('detections',[])
        # ✅ Scale correction
        scale  = img_info.get('scale_used', 1.0)
        img_w  = img_info.get('image_width',  None)
        img_h  = img_info.get('image_height', None)
        # Original image dimensions (divide by scale)
        orig_w = int(img_w / scale) if img_w else None
        orig_h = int(img_h / scale) if img_h else None
        iname  = img_info.get('image_name', img_info.get('image',''))
        stats['raw']+=len(raw)

        # ✅ Fix all coordinates before WBF
        raw_fixed = [fix_coordinates(d, scale) for d in raw]

        merged=wbf_merge(raw_fixed, WBF_IOU)
        stats['wbf']+=len(merged)

        processed=[]
        for det in merged:
            yolo_class=det.get('class','')

            # Class map
            class_label,class_conf=map_yolo_class(yolo_class,pkl_labels)
            
            # Vector
            vec_label,vec_score,vec_top3=vector_match(det,norm_db)

            # Final label decision
            if class_label:
                vec_agrees=(vec_label==class_label)
                if vec_agrees: class_conf=min(class_conf+0.1,1.0)
                final_label=class_label
            else:
                final_label=vec_label
                class_conf=0.0

            # Spatial — returns float: 1.0/0.5/0.0
            spatial, sp_reason = get_spatial_score(det, orig_w, orig_h)
            if spatial == 0.0: stats['sp_fail'] += 1

            yc = det.get('yolo_conf', 0.5)

            # Final score
            # spatial=0.0 → noise (max 0.90), spatial=0.5 → soft penalty, spatial=1.0 → full
            final_sc = round(
                W_YOLO * yc +
                W_CLASS * class_conf +
                W_VECTOR * vec_score +
                W_SPATIAL * spatial, 4)

            # Hard reject noise: spatial=0 AND score<0.70
            if spatial == 0.0 and final_sc < 0.70:
                dec = 'REJECTED'
            elif final_sc >= FINAL_THRESHOLD and final_label != 'Unknown':
                dec = 'DETECTED'
            else:
                dec = 'REJECTED'

            if dec == 'DETECTED': stats['matched'] += 1
            else: stats['rejected'] += 1

            processed.append({
                'x':round(det['x'],2),'y':round(det['y'],2),
                'w':round(det['w'],2),'h':round(det['h'],2),
                'matched_label': final_label if dec=='DETECTED' else 'Unknown',
                'yolo_class':    yolo_class,
                'decision':      dec,
                'scores':{
                    'final':   final_sc,
                    'yolo':    round(yc,4),
                    'class':   round(class_conf,4),
                    'vector':  round(vec_score,4),
                    'spatial': spatial,
                },
                'spatial_reason': sp_reason,
                'scale_used':     scale,
                'merged_count':   det.get('merged_count',1),
                'top3_vector':    [{'label':l,'score':round(s,4)} for l,s in vec_top3],
            })

        all_results.append({'image':iname,'detections':processed,'scale_used':scale})

        # Visualize on ORIGINAL image
        ip=find_img(iname, IMAGES_FOLDER)
        if ip:
            img_cv=cv2.imread(ip)
            if img_cv is not None:
                # Verify image size matches expected original size
                h_actual,w_actual=img_cv.shape[:2]
                print(f"  📐 {os.path.basename(iname)}: image={w_actual}x{h_actual}, "
                      f"expected_orig={orig_w}x{orig_h}, scale={scale}")

                for det in processed: draw_det(img_cv,det)
                nd=sum(1 for d in processed if d['decision']=='DETECTED')
                cv2.putText(img_cv,
                    f"Total:{len(processed)} Matched:{nd} Rejected:{len(processed)-nd} Scale:{scale}",
                    (5,22),FONT,0.55,(255,255,0),2,cv2.LINE_AA)
                lh=img_cv.shape[0]
                cv2.rectangle(img_cv,(5,lh-55),(220,lh-5),(0,0,0),-1)
                cv2.putText(img_cv,"GREEN=Matched",(8,lh-38),FONT,0.38,COLOR_DETECTED,1)
                cv2.putText(img_cv,"RED=Rejected", (8,lh-22),FONT,0.38,COLOR_REJECTED,1)
                cv2.putText(img_cv,"ORANGE=Spatial",(8,lh-6), FONT,0.38,COLOR_SPATIAL,1)
                op=os.path.join(OUTPUT_FOLDER,"viz_"+os.path.basename(iname))
                cv2.imwrite(op,img_cv)
                print(f"  ✅ {nd}/{len(processed)} matched → {os.path.basename(op)}")
                viz_ok+=1
        else:
            print(f"  ❌ Image not found: {iname}")
            print(f"     Add correct path to IMAGES_FOLDER")

    with open(OUTPUT_JSON,'w') as f: json.dump(all_results,f,indent=2)

    print("\n"+"="*65)
    print("📊 REPORT")
    print("="*65)
    print(f"  Raw        : {stats['raw']}")
    print(f"  After WBF  : {stats['wbf']}")
    print(f"  ✅ Matched : {stats['matched']}")
    print(f"  ❌ Rejected: {stats['rejected']}")
    print(f"  🚫 Spatial : {stats['sp_fail']}")
    print(f"  🖼️  Viz    : {viz_ok}/{len(yolo_data)}")
    print(f"\n  📁 {OUTPUT_JSON}\n  📁 {OUTPUT_FOLDER}/")
    print("\n✅ Done!")

if __name__=="__main__":
    main()