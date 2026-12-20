#include <ap_int.h>
#include <hls_stream.h>
#include <fstream>
#include <iostream>
#include <vector>
#include <cstdint>
#include <cstdlib>
#include "stream_tools.h"

using namespace hls;
using namespace std;

void cwru2ch(stream<my_ap_axis> &in, stream<my_ap_axis> &out, const unsigned reps);

int main(int argc, char **argv) {
    const char *in_path = (argc > 1) ? argv[1] : "D:/AITemp/sess_5dd4ece2/verify_ip/inputs_all.bin";
    const char *exp_path = (argc > 2) ? argv[2] : "D:/AITemp/sess_5dd4ece2/verify_ip/expected_beats.bin";
    const unsigned reps = (argc > 3) ? (unsigned)atoi(argv[3]) : 32u;

    const unsigned in_bytes = 32u * 32u * 2u;      // NHWC, 2 channels
    const unsigned in_beats = in_bytes / 8u;       // 256 beats/frame
    const unsigned out_beats = 8u;                 // 8 x 64-bit beats/frame

    vector<unsigned char> buf((size_t)reps * in_bytes);
    ifstream fin(in_path, ios::binary);
    if (!fin) {
        cerr << "cannot open input " << in_path << endl;
        return 1;
    }
    fin.read((char *)buf.data(), (streamsize)buf.size());
    if ((size_t)fin.gcount() != buf.size()) {
        cerr << "short input read: " << fin.gcount() << " != " << buf.size() << endl;
        return 1;
    }
    vector<uint64_t> expv((size_t)reps * out_beats);
    ifstream fexp(exp_path, ios::binary);
    if (!fexp) {
        cerr << "cannot open expected " << exp_path << endl;
        return 1;
    }
    fexp.read((char *)expv.data(), (streamsize)(expv.size() * sizeof(uint64_t)));
    if ((size_t)fexp.gcount() != expv.size() * sizeof(uint64_t)) {
        cerr << "short expected read: " << fexp.gcount() << " != " << expv.size() * sizeof(uint64_t) << endl;
        return 1;
    }

    stream<my_ap_axis> in_s;
    stream<my_ap_axis> out_s;

    const unsigned total_in = reps * in_beats;
    for (unsigned i = 0; i < total_in; ++i) {
        my_ap_axis beat;
        beat.data = 0;
        beat.keep = 0xff;
        beat.strb = 0xff;
        beat.last = (i == total_in - 1) ? 1 : 0;
        for (unsigned b = 0; b < 8; ++b) {
            beat.data((int)(8 * b + 7), (int)(8 * b)) = buf[(size_t)i * 8 + b];
        }
        in_s.write(beat);
    }

    cwru2ch(in_s, out_s, reps);

    vector<uint64_t> outv((size_t)reps * out_beats);
    unsigned bad_last = 0;
    for (unsigned i = 0; i < reps * out_beats; ++i) {
        if (out_s.empty()) {
            cerr << "output stream ended early at beat " << i << endl;
            return 1;
        }
        my_ap_axis beat = out_s.read();
        outv[i] = beat.data.to_uint64();
        bool expected_last = (i == reps * out_beats - 1);
        if ((bool)beat.last != expected_last) {
            ++bad_last;
            cerr << "last mismatch at beat " << i << " got " << (int)beat.last << endl;
        }
        if (beat.keep != 0xff) {
            cerr << "keep mismatch at beat " << i << " got " << (int)beat.keep << endl;
            return 1;
        }
    }
    if (!out_s.empty()) {
        cerr << "output stream has extra beats: " << out_s.size() << endl;
        return 1;
    }

    unsigned mismatches = 0;
    for (unsigned i = 0; i < outv.size(); ++i) {
        if (outv[i] != expv[i]) {
            if (mismatches < 5) {
                cerr << "mismatch at beat " << i << " got " << outv[i]
                     << " expected " << expv[i] << endl;
            }
            ++mismatches;
        }
    }

    cout << "CWru2ch test checked " << outv.size() << " beats (" << reps
         << " frames), mismatches=" << mismatches << ", bad_last=" << bad_last << endl;
    return (mismatches || bad_last) ? 1 : 0;
}
