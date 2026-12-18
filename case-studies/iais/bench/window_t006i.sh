#!/bin/bash
# T006 window I (P-036): served A/B, prod l2b4 vs t006 with B70_T006_PAD=6, interleaved twice.
cd <repo>/case-studies/iais/bench
LOADER=ccload_greedy.py ./served_ab2.sh t006i "P1|iais:1.9.1-l2b4| T1|iais:1.9.1-t006|B70_T006_PAD=6 P2|iais:1.9.1-l2b4| T2|iais:1.9.1-t006|B70_T006_PAD=6"
