from pathlib import Path
import sys

import cv2
import numpy as np
import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
import native_jpegs


@pytest.mark.parametrize('quality',[95,97])
def test_archived_jpg_matches_original_file_bytes_and_grayscale(tmp_path,quality):
    image=np.random.default_rng(713).integers(0,256,(72,89,3),dtype='u1')
    video=tmp_path/'source.avi'
    writer=cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*'FFV1'),30,(88,72))
    assert writer.isOpened()
    writer.write(image[:,:88]);writer.release()
    cap=cv2.VideoCapture(str(video))
    ok,image=cap.read();cap.release()
    assert ok
    loose=tmp_path/'loose.jpg'
    assert cv2.imwrite(str(loose),image,[cv2.IMWRITE_JPEG_QUALITY,quality])
    native_jpegs.initialize(tmp_path)
    writer=native_jpegs.Writer(tmp_path,quality)
    writer.add('images/frame.jpg',video,0);writer.close()
    reader=native_jpegs.Reader(tmp_path)
    try:
        assert reader.names()==['images/frame.jpg']
        assert reader.jpeg('images/frame.jpg')==loose.read_bytes()
        for flags in (cv2.IMREAD_COLOR,cv2.IMREAD_GRAYSCALE):
            np.testing.assert_array_equal(reader.image('images/frame.jpg',flags),cv2.imread(str(loose),flags))
        with pytest.raises(FileNotFoundError):
            reader.jpeg('images/missing.jpg')
    finally:
        reader.close()
