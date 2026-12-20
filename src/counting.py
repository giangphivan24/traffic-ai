"""Đếm phương tiện theo hướng qua vạch cấu hình từ các quỹ đạo quan sát được (tọa độ chuẩn hóa)."""
import math
import numpy as np


class LineCounter:
    def __init__(self, lines, max_gap=.6):
        self.lines,self.max_gap = lines,max_gap
        self.history,self.emitted = {},set()

    def update(self, track_id, box, label, observations, seconds, shape):
        h,w = shape[:2]
        # Lấy điểm giữa cạnh dưới hộp bao (chuẩn hóa về [0, 1]) làm vị trí xe trên mặt đường.
        point = np.array([(box[0]+box[2])/2/w,box[3]/h])
        events = []
        for line in self.lines:
            a,b = np.asarray(line['points'],dtype=float)
            vector = b-a
            length = np.linalg.norm(vector)
            # Khoảng cách có dấu từ điểm đến đường thẳng vạch (dấu cho biết xe đang ở bên nào vạch).
            distance = (vector[0]*(point[1]-a[1])-vector[1]*(point[0]-a[0]))/length
            # Bỏ qua vùng đệm (deadband) sát vạch để tránh rung hộp bao gây đếm lặp.
            if abs(distance) <= line.get('deadband',.005):
                continue
            key = track_id,line['id']
            current = dict(point=point,seconds=seconds,distance=distance)
            old = self.history.get(key)
            self.history[key] = current
            # Yêu cầu xe đã xuất hiện đủ >= 3 khung và không gián đoạn quá max_gap giây.
            if old is None or observations < 3 or not 0 < seconds-old['seconds'] <= self.max_gap:
                continue
            # Chỉ xét khi khoảng cách đổi dấu (xe đi từ bên này sang bên kia đường thẳng vạch).
            if old['distance']*distance >= 0:
                continue
            # Nội suy giao điểm cắt vạch và kiểm tra giao điểm nằm trên đoạn vạch hữu hạn (0..1),
            # đồng thời chặn các bước nhảy vị trí bất thường (> 25% khung hình).
            fraction = old['distance']/(old['distance']-distance)
            crossing = old['point']+fraction*(point-old['point'])
            along = np.dot(crossing-a,vector)/length**2
            if not 0 <= along <= 1 or np.linalg.norm(point-old['point']) > .25:
                continue
            direction = 'negative_to_positive' if distance>0 else 'positive_to_negative'
            # Mỗi Track ID chỉ được tính tối đa 1 lượt trên cùng vạch và cùng hướng đi.
            event_key = track_id,line['id'],direction
            if event_key in self.emitted or direction not in line.get('directions',['negative_to_positive','positive_to_negative']):
                continue
            self.emitted.add(event_key)
            events.append(dict(track_id=track_id,line_id=line['id'],direction=direction,
                source_seconds=round(old['seconds']+fraction*(seconds-old['seconds']),6),
                vehicle_class=label,crossing_x=float(crossing[0]),crossing_y=float(crossing[1])))
        # Track ID không lặp lại trong một phiên: khóa sự kiện giữ quy tắc đếm tối đa 1 lần,
        # còn lịch sử vị trí quá hạn max_gap có thể loại bỏ để gọn bộ nhớ.
        self.history={k:v for k,v in self.history.items() if seconds-v['seconds']<=self.max_gap}
        return events


def validate_lines(lines):
    if not isinstance(lines,list):
        raise ValueError('count_lines phải là danh sách.')
    ids=set()
    for line in lines:
        if not isinstance(line,dict) or not isinstance(line.get('id'),str) or not line['id'].strip() or line['id'] in ids:
            raise ValueError('Mỗi count line cần id riêng, không rỗng.')
        ids.add(line['id'])
        points=np.asarray(line.get('points',[]),dtype=float)
        if points.shape!=(2,2) or not np.isfinite(points).all() or np.any(points<0) or np.any(points>1) or np.linalg.norm(points[1]-points[0])<.01:
            raise ValueError('count line cần hai điểm khác nhau theo tỷ lệ 0..1.')
        deadband=line.get('deadband',.005)
        if not isinstance(deadband,(int,float)) or not math.isfinite(deadband) or not 0 < deadband < .1:
            raise ValueError('count line deadband phải trong (0,.1).')
        directions=line.get('directions',['negative_to_positive','positive_to_negative'])
        if not isinstance(directions,list) or not directions or any(d not in {'negative_to_positive','positive_to_negative'} for d in directions):
            raise ValueError('count line directions không hợp lệ.')
    return lines
