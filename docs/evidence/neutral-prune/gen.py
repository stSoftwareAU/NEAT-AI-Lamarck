import json, random, struct, math, os, sys
out = sys.argv[1]; random.seed(305)
NI, NH, NO, NREC, NFILES = 10, 24, 1, 24000, 4
# teacher: smooth nonlinear target + small noise
A = [[random.gauss(0,0.6) for _ in range(NI)] for _ in range(6)]
c = [random.gauss(0,1) for _ in range(6)]
os.makedirs(f"{out}/data", exist_ok=True)
per = NREC // NFILES
for f in range(NFILES):
    buf = bytearray()
    for _ in range(per):
        x = [random.uniform(-1,1) for _ in range(NI)]
        y = sum(ci*math.tanh(sum(a*xi for a,xi in zip(row,x))) for ci,row in zip(c,A))*0.3 + random.gauss(0,0.02)
        buf += struct.pack(f"<{NI+NO}f", *x, y)
    open(f"{out}/data/{f}.bin","wb").write(buf)
# incumbent student: random sparse 2-layer-ish net, as an evolved creature would carry
neurons=[{"type":"hidden","uuid":f"h{i}","bias":round(random.gauss(0,0.2),4),"squash":"TANH"} for i in range(NH)]
neurons.append({"type":"output","uuid":"o0","bias":0.0,"squash":"IDENTITY"})
syn=[]
for i in range(NH):
    for j in range(NI):
        if random.random()<0.5: syn.append({"fromUUID":f"input-{j}","toUUID":f"h{i}","weight":round(random.gauss(0,0.5),4)})
    for k in range(i+1,NH):
        if random.random()<0.08: syn.append({"fromUUID":f"h{i}","toUUID":f"h{k}","weight":round(random.gauss(0,0.3),4)})
    if random.random()<0.8: syn.append({"fromUUID":f"h{i}","toUUID":"o0","weight":round(random.gauss(0,0.3),4)})
for j in range(NI):
    if random.random()<0.3: syn.append({"fromUUID":f"input-{j}","toUUID":"o0","weight":round(random.gauss(0,0.2),4)})
json.dump({"semanticVersion":"4.0.0","forwardOnly":True,"input":NI,"output":NO,"neurons":neurons,"synapses":syn},open(f"{out}/creature.json","w"),indent=1)
print(len(syn),"synapses")
