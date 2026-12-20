import os, mmap, struct, ctypes, time, sys, re

# Usage:
#   sudo python3 infer_ip.py [input_file] [max_frames] [--feat | --raw]
#   Default input is /mnt/usb/synthetic_all_shuffled_feat.bin: preprocessed
#   2048-byte feature windows, read directly from the USB drive and sent to
#   the accelerator.  Use --raw for int16 LE raw windows (12000 samples =
#   24000 bytes per window), converted in memory by cwru_preprocess.py.

PAGE = 4096
IN_SIZE = 2048
OUT_OFF = 2048
OUT_SIZE = 64
DEFAULT_IN = '/mnt/usb/synthetic_all_shuffled_feat.bin'

DMA_MM2S_DMACR = 0x00
DMA_MM2S_DMASR = 0x04
DMA_MM2S_SA = 0x18
DMA_MM2S_SA_MSB = 0x1C
DMA_MM2S_LENGTH = 0x28
DMA_S2MM_DMACR = 0x30
DMA_S2MM_DMASR = 0x34
DMA_S2MM_DA = 0x48
DMA_S2MM_DA_MSB = 0x4C
DMA_S2MM_LENGTH = 0x58

IP_AP_CTRL = 0x00
IP_GIE = 0x04
IP_IER = 0x08
IP_ISR = 0x0C
IP_REPS = 0x10


def rd(mm, off):
    return struct.unpack_from('<I', mm, off)[0]


def wr(mm, off, val):
    struct.pack_into('<I', mm, off, val & 0xFFFFFFFF)


def make_cache_thunks():
    code = mmap.mmap(-1, 4096, prot=mmap.PROT_READ | mmap.PROT_WRITE | mmap.PROT_EXEC)
    code[0:8] = bytes.fromhex('207a0bd5c0035fd6')   # dc cvac, x0 ; ret
    code[16:24] = bytes.fromhex('207e0bd5c0035fd6')  # dc civac, x0 ; ret
    base = ctypes.addressof(ctypes.c_char.from_buffer(code))
    return ctypes.CFUNCTYPE(None, ctypes.c_uint64)(base), ctypes.CFUNCTYPE(None, ctypes.c_uint64)(base + 16), code


def cache_lines(fn, addr, length):
    end = addr + length
    a = addr & ~63
    while a < end:
        fn(a)
        a += 64


def scan_low(buf, base, length):
    pm = open('/proc/self/pagemap', 'rb')
    try:
        for off in range(0, length, PAGE):
            a = base + off
            pm.seek((a // 4096) * 8)
            e = struct.unpack('<Q', pm.read(8))[0]
            if ((e >> 63) & 1) and 0 < (e & ((1 << 55) - 1)) < 0x100000:
                return off, e & ((1 << 55) - 1)
        return None, None
    finally:
        pm.close()


def alloc_low_page():
    keep = []

    def alloc_chunk(size):
        m = mmap.mmap(-1, size, prot=mmap.PROT_READ | mmap.PROT_WRITE)
        if hasattr(mmap, 'MADV_NOHUGEPAGE'):
            try:
                m.madvise(mmap.MADV_NOHUGEPAGE)
            except Exception:
                pass
        for off in range(0, size, PAGE):
            m[off] = 1
        a = ctypes.addressof(ctypes.c_char.from_buffer(m))
        keep.append(m)
        return m, a

    m, a = alloc_chunk(PAGE)
    off, pf = scan_low(m, a, PAGE)
    if pf is not None:
        return keep, m, a, pf, 0

    def zone_normal():
        txt = open('/proc/zoneinfo').read()
        mm = re.search(r'Node 0, zone\s+Normal\n(.*?)\nNode 0, zone', txt, re.S)
        blk = mm.group(1)
        free = int(re.search(r'pages free\s+(\d+)', blk).group(1))
        low = int(re.search(r'low\s+(\d+)', blk).group(1))
        return free, low

    free, low = zone_normal()
    print('normal zone before drain', free, low, flush=True)
    drain = 0
    while free > low + 2048 and drain < 1300 * 1024 * 1024:
        chunk = 64 * 1024 * 1024
        alloc_chunk(chunk)
        drain += chunk
        free, low = zone_normal()
    print('drained MB', drain // (1024 * 1024), 'free', free, 'low', low, flush=True)
    for attempt in range(4):
        size = 128 * 1024 * 1024
        m, a = alloc_chunk(size)
        off, pf = scan_low(m, a, size)
        if pf is not None:
            print('found low page in chunk', attempt, 'off', hex(off), 'pfn', hex(pf), flush=True)
            return keep, m, a + off, pf, off
        print('no low page in chunk', attempt, 'normal', zone_normal(), flush=True)
    raise SystemExit('no low page found')


def load_preprocessor():
    import importlib.util
    here = os.path.dirname(os.path.abspath(__file__))
    for p in ('/mnt/usb/cwru_preprocess.py',
              os.path.join(here, 'cwru_preprocess.py'),
              '/home/ubuntu/cwru_preprocess.py'):
        if os.path.exists(p):
            spec = importlib.util.spec_from_file_location('cwru_preprocess', p)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            print('preprocessor', p, flush=True)
            return mod
    raise SystemExit('cwru_preprocess.py not found')


def main():
    args = sys.argv[1:]
    raw_mode = False
    if '--feat' in args:
        raw_mode = False
        args = [a for a in args if a != '--feat']
    if '--raw' in args:
        raw_mode = True
        args = [a for a in args if a != '--raw']
    in_path = args[0] if len(args) > 0 else DEFAULT_IN
    max_frames = int(args[1]) if len(args) > 1 else 0
    frame_in = 24000 if raw_mode else IN_SIZE
    if not os.path.exists(in_path):
        raise SystemExit('input file not found: ' + in_path)
    fsize = os.path.getsize(in_path)
    if fsize % frame_in != 0:
        raise SystemExit(f'input size {fsize} is not a multiple of {frame_in}')
    n_total = fsize // frame_in
    n = n_total if max_frames <= 0 else min(max_frames, n_total)
    print('input', in_path, 'mode', 'raw' if raw_mode else 'features',
          'frames', n, 'of', n_total, flush=True)
    cp = load_preprocessor() if raw_mode else None
    if raw_mode:
        import numpy as np

    keep, buf, addr, pfn, boff = alloc_low_page()
    phys = pfn * 4096
    print('low page vaddr', hex(addr), 'pfn', hex(pfn), 'phys', hex(phys), flush=True)
    cvac, civac, code = make_cache_thunks()

    fd_dma = os.open('/dev/uio4', os.O_RDWR | os.O_SYNC)
    fd_ip = os.open('/dev/uio5', os.O_RDWR | os.O_SYNC)
    dma = mmap.mmap(fd_dma, 0x10000, prot=mmap.PROT_READ | mmap.PROT_WRITE, flags=mmap.MAP_SHARED, offset=0)
    ip = mmap.mmap(fd_ip, 0x10000, prot=mmap.PROT_READ | mmap.PROT_WRITE, flags=mmap.MAP_SHARED, offset=0)

    feat = open(in_path, 'rb')
    for cr in (DMA_MM2S_DMACR, DMA_S2MM_DMACR):
        wr(dma, cr, 0x4)
        t0 = time.time()
        while time.time() - t0 < 1.0 and (rd(dma, cr) & 4):
            time.sleep(0.001)
    wr(dma, DMA_MM2S_DMASR, 0x7F00)
    wr(dma, DMA_S2MM_DMASR, 0x7F00)
    wr(dma, DMA_MM2S_DMACR, 0x1)
    wr(dma, DMA_S2MM_DMACR, 0x1)
    wr(ip, IP_ISR, 0x1)

    t_all = time.perf_counter()
    t_pre = 0.0
    frame_ms_list = []
    accel_ms_list = []
    io_ms_list = []
    pre_ms_list = []
    outbuf = bytearray(n * OUT_SIZE)
    preds = bytearray(n)
    csv_lines = ['frame,pred,class,score0,score1,score2,score3\n']
    names = ['Normal', 'IR', 'OR', 'B']
    counts = [0, 0, 0, 0]
    for i in range(n):
        t_frame0 = time.perf_counter()
        t_p = 0.0
        if raw_mode:
            t_p0 = time.perf_counter()
            raw = feat.read(frame_in)
            if len(raw) != frame_in:
                raise RuntimeError(f'frame {i} short raw read')
            seg = np.frombuffer(raw, dtype='<i2').astype(np.float64) / 32768.0
            row = cp.compute_features(seg)
            t_p = time.perf_counter() - t_p0
            t_pre += t_p
        else:
            row = feat.read(IN_SIZE)
            if len(row) != IN_SIZE:
                raise RuntimeError(f'frame {i} short feature read')
        buf[boff:boff + IN_SIZE] = row
        buf[boff + OUT_OFF:boff + OUT_OFF + OUT_SIZE] = b'\x00' * OUT_SIZE
        cache_lines(cvac, addr, IN_SIZE)
        cache_lines(civac, addr + OUT_OFF, OUT_SIZE)

        wr(dma, DMA_MM2S_DMASR, 0x7F00)
        wr(dma, DMA_S2MM_DMASR, 0x7F00)
        wr(dma, DMA_S2MM_DA, phys + OUT_OFF)
        wr(dma, DMA_S2MM_DA_MSB, 0)
        wr(dma, DMA_S2MM_LENGTH, OUT_SIZE)
        wr(dma, DMA_MM2S_SA, phys)
        wr(dma, DMA_MM2S_SA_MSB, 0)
        wr(dma, DMA_MM2S_LENGTH, IN_SIZE)
        wr(ip, IP_ISR, 0x1)
        wr(ip, IP_REPS, 1)
        t_issue = time.perf_counter()
        wr(ip, IP_AP_CTRL, 0x01)

        ip_done = mm_done = sm_done = False
        t_ip_done = None
        while True:
            now = time.perf_counter()
            if not ip_done and (rd(ip, IP_AP_CTRL) & 0x2):
                ip_done = True
                t_ip_done = now
            sr1 = rd(dma, DMA_MM2S_DMASR)
            sr2 = rd(dma, DMA_S2MM_DMASR)
            if not mm_done and (sr1 & 0x1000):
                mm_done = True
            if not sm_done and (sr2 & 0x1000):
                sm_done = True
            if ip_done and mm_done and sm_done:
                break
            if now - t_issue > 0.5:
                raise RuntimeError(f'frame {i} timeout ip={ip_done} mm={mm_done} sm={sm_done} sr1={sr1:#x} sr2={sr2:#x} ctrl={rd(ip, IP_AP_CTRL):#x}')
        t_done = time.perf_counter()
        cache_lines(civac, addr + OUT_OFF, OUT_SIZE)
        got = bytes(buf[boff + OUT_OFF:boff + OUT_OFF + OUT_SIZE])
        outbuf[i * OUT_SIZE:(i + 1) * OUT_SIZE] = got
        v = struct.unpack('<16i', got)
        sc = [0, 0, 0, 0]
        for h in range(2):
            for pair in range(2):
                for col in range(2):
                    k = h * 4 + pair * 2 + col
                    sc[2 * pair] += v[2 * k]
                    sc[2 * pair + 1] += v[2 * k + 1]
        pred = max(range(4), key=lambda c: sc[c])
        preds[i] = pred
        counts[pred] += 1
        csv_lines.append(f'{i},{pred},{names[pred]},{sc[0]},{sc[1]},{sc[2]},{sc[3]}\n')
        frame_ms_list.append(1000.0 * (time.perf_counter() - t_frame0))
        accel_ms_list.append(1000.0 * (t_ip_done - t_issue))
        io_ms_list.append(1000.0 * (t_done - t_issue))
        pre_ms_list.append(1000.0 * t_p)
        if (i + 1) % 1000 == 0:
            print('progress', i + 1, 'pred_counts', counts, 'elapsed', round(time.perf_counter() - t_all, 2), flush=True)

    elapsed = time.perf_counter() - t_all
    def stats(name, vals):
        if not vals:
            return
        s = sorted(vals)
        mean = sum(s) / len(s)
        med = s[len(s) // 2] if len(s) % 2 else 0.5 * (s[len(s)//2 - 1] + s[len(s)//2])
        pct = lambda p: s[min(len(s) - 1, int(round(p * (len(s) - 1))))]
        print(f'{name}: mean={mean:.4f} median={med:.4f} p95={pct(.95):.4f} p99={pct(.99):.4f} min={s[0]:.4f} max={s[-1]:.4f} ms', flush=True)
    print('DONE frames', n, 'elapsed_sec', round(elapsed, 4), 'ms_per_frame', round(1000 * elapsed / n, 4),
          'frames_per_sec', round(n / elapsed, 1), flush=True)
    stats('accelerator_ap_start_to_ap_done_ms', accel_ms_list)
    stats('ap_start_to_all_done_ms', io_ms_list)
    stats('full_loop_per_frame_ms', frame_ms_list)
    if raw_mode:
        stats('preprocess_ms', pre_ms_list)
    if raw_mode:
        print('raw mode preprocess_sec', round(t_pre, 3),
              'ms_per_frame_pre', round(1000 * t_pre / n, 4), flush=True)
    print('pred_counts [Normal,IR,OR,B]:', counts, flush=True)
    with open('/home/ubuntu/hw_timing.csv', 'w') as f:
        f.write('frame,frame_ms,preprocess_ms,accel_ms,io_wait_ms\n')
        for i in range(n):
            f.write(f'{i},{frame_ms_list[i]:.4f},{pre_ms_list[i]:.4f},{accel_ms_list[i]:.4f},{io_ms_list[i]:.4f}\n')
    with open('/home/ubuntu/hw_beats_all.bin', 'wb') as f:
        f.write(bytes(outbuf))
    with open('/home/ubuntu/hw_pred_u8.bin', 'wb') as f:
        f.write(bytes(preds))
    with open('/home/ubuntu/hw_pred.csv', 'w') as f:
        f.writelines(csv_lines)
    print('saved /home/ubuntu/hw_beats_all.bin /home/ubuntu/hw_pred_u8.bin /home/ubuntu/hw_pred.csv', flush=True)
    print('first 10 predictions:', flush=True)
    for i in range(min(10, n)):
        print(i, preds[i], names[preds[i]], flush=True)

    feat.close()
    dma.close()
    ip.close()
    os.close(fd_dma)
    os.close(fd_ip)


if __name__ == '__main__':
    main()
