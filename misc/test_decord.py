import sys
import traceback

try:
    import decord._ffi.base as base
    print('Base loaded:', base)
    print('Library:', base._LIB)
except Exception as e:
    print('Error loading base:')
    traceback.print_exc()

try:
    import decord
    print('Decord loaded:', decord)
    print('Dir:', dir(decord))
except Exception as e:
    print('Error loading decord:')
    traceback.print_exc()

try:
    from decord import VideoReader
    print('VideoReader loaded:', VideoReader)
except Exception as e:
    print('Error loading VideoReader:')
    traceback.print_exc()

