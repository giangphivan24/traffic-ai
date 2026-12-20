"""Nhận diện màu tín hiệu đèn cho camera cố định và bộ lọc pha theo thời gian.

Ngưỡng màu HSV chỉ là cấu hình bổ trợ theo từng camera, không thay thế bộ phát hiện đèn.
Trạng thái unknown không đồng nghĩa với đèn tắt (off); kết quả detector, đọc màu ROI
và trạng thái lọc theo thời gian được tách riêng rõ ràng.
"""
import cv2
import numpy as np


def roi_colour(frame, roi, config):
    """Đọc màu đèn trong vùng ROI theo không gian HSV và dải vị trí bóng đèn."""
    h,w = frame.shape[:2]
    x1,y1,x2,y2 = np.round(np.array(roi)*[w,h,w,h]).astype(int)
    crop = frame[y1:y2,x1:x2]
    if not crop.size or min(crop.shape[:2]) < 4:
        return dict(label='unknown',confidence=0.,reason='empty_roi',areas={})
    # Chỉ giữ các điểm ảnh đủ bão hòa và độ sáng để loại nền tối, sau đó xóa vùng bảng đếm ngược.
    hue,sat,val = cv2.split(cv2.cvtColor(crop,cv2.COLOR_BGR2HSV))
    active = (sat >= config.get('min_saturation',85)) & (val >= config.get('min_value',150))
    for region in config.get('exclusions',[]):
        left,top,right,bottom=np.round(np.array(region)*[w,h,w,h]).astype(int)
        left,right=max(0,left-x1),min(crop.shape[1],right-x1)
        top,bottom=max(0,top-y1),min(crop.shape[0],bottom-y1)
        if left<right and top<bottom:
            active[top:bottom,left:right]=False
    masks = {'red':active & ((hue<12)|(hue>168)),
             'yellow':active & (hue>=15) & (hue<36),
             'green':active & (hue>=36) & (hue<98)}
    bands = config.get('lamp_bands')
    if bands:
        # Đèn LED đỏ quá sáng có thể ngả vàng ở tâm; dùng dải vị trí bóng (lamp_bands)
        # để phân biệt bóng đỏ phía trên với bóng vàng ở giữa.
        masks['red'] = active & ((hue<36)|(hue>168))
        vertical = np.arange(crop.shape[0])/crop.shape[0]
        for label,(lower,upper) in bands.items():
            masks[label] &= ((vertical>=lower)&(vertical<upper))[:,None]
    # Đo diện tích thành phần liên thông lớn nhất của từng màu để loại điểm nhiễu rời rạc;
    # màu thắng phải vượt diện tích tối thiểu và trội hơn màu đứng thứ hai theo dominance_ratio.
    areas = {}
    for label, mask in masks.items():
        _,_,stats,_ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
        areas[label] = int(max(stats[1:,cv2.CC_STAT_AREA],default=0))
    ordered = sorted(areas,key=areas.get,reverse=True)
    best,second = ordered[:2]
    # Ngưỡng diện tích tương đối giữ nguyên tác dụng khi đổi độ phân giải video;
    # sàn tối thiểu 4 điểm ảnh giúp loại điểm nhiễu rời rạc mà không nội suy phóng ảnh.
    minimum = max(4, config.get('min_area_fraction',.001)*crop.shape[0]*crop.shape[1])
    if areas[best] < minimum:
        return dict(label='unknown',confidence=0.,reason='no_lit_component',areas=areas)
    ratio = areas[best]/max(1,areas[second])
    if ratio < config.get('dominance_ratio',1.4):
        return dict(label='unknown',confidence=0.,reason='mixed_colour',areas=areas)
    # Đây là điểm mức độ trội của thành phần màu, không phải xác suất đã hiệu chuẩn của mô hình.
    return dict(label=best,confidence=round(1-areas[second]/max(1,areas[best]),6),
                reason='lit_component',areas=areas)


def signal_observation(detections, colour=None):
    """Hợp nhất kết quả detector đèn với màu HSV trong ROI; trả về unknown nếu hai nguồn mâu thuẫn."""
    labels = {item[1] for item in detections}
    model_label = next(iter(labels)) if len(labels)==1 else 'unknown'
    model_conf = max((item[2] for item in detections),default=0.)
    if len(labels)>1:
        return dict(label='unknown',confidence=0.,method='conflict',reason='detector_conflict')
    if colour and colour['label'] != 'unknown':
        if model_label != 'unknown' and model_label != colour['label']:
            return dict(label='unknown',confidence=0.,method='conflict',reason='model_roi_conflict')
        return dict(label=colour['label'],confidence=colour['confidence'],
                    method='model+roi' if detections else 'roi_colour',reason=colour['reason'])
    if detections:
        return dict(label=model_label,confidence=model_conf,method='detector',reason='detected')
    return dict(label='unknown',confidence=0.,method='none',
                reason=colour['reason'] if colour else 'not_detected')


class SignalState:
    """Xác nhận pha đèn mới, giữ tạm khi mất quan sát ngắn và tách rõ trường hợp mâu thuẫn.

    Khi thấy màu mâu thuẫn, bộ lọc xóa pha cũ ngay trong lúc chờ xác nhận màu mới
    (không giữ đỏ đè lên xanh hoặc ngược lại). Trạng thái giữ tạm (held) được đánh dấu
    riêng và tự nó không đủ căn cứ để kết luận vi phạm.
    """
    def __init__(self, confirm_seconds=.12, hold_seconds=.75):
        self.confirm_seconds,self.hold_seconds = confirm_seconds,hold_seconds
        self.reset()

    def reset(self):
        self.label = self.pending = 'unknown'
        self.last_seen = self.confirmed_at = self.pending_since = None
        self.previous = None
        self.count = 0

    def update(self, observation, seconds):
        # Đặt lại trạng thái nếu dòng thời gian bị gián đoạn quá lâu hoặc quay ngược.
        if self.previous is not None and (seconds < self.previous or seconds-self.previous > max(.6,self.hold_seconds)):
            self.reset()
        self.previous = seconds
        label = observation['label']
        result = dict(label='unknown',confidence=0.,status='unknown',
                      last_observed_seconds=self.last_seen,confirmed_at=self.confirmed_at,age_seconds=None)
        if label == 'unknown':
            self.pending,self.count = 'unknown',0
            conflict = observation['method']=='conflict'
            # Khi mất quan sát ngắn (không có mâu thuẫn màu), giữ tạm pha cũ tối đa hold_seconds (status='held').
            if not conflict and self.label!='unknown' and self.last_seen is not None and seconds-self.last_seen <= self.hold_seconds:
                result.update(label=self.label,status='held',age_seconds=round(seconds-self.last_seen,6))
            else:
                self.label = 'unknown'
            return result
        # Pha tiếp tục khớp với màu đã ổn định -> trả về status='observed'.
        if label == self.label:
            self.last_seen = seconds
            self.pending,self.count = 'unknown',0
            return dict(label=label,confidence=observation['confidence'],status='observed',
                        last_observed_seconds=seconds,confirmed_at=self.confirmed_at,age_seconds=0.)
        # Xuất hiện màu khác: xóa pha cũ ngay, chuyển sang chờ xác nhận (pending) đủ >= 2 khung và confirm_seconds.
        self.label = 'unknown'
        if self.pending != label:
            self.pending,self.pending_since,self.count = label,seconds,1
        else:
            self.count += 1
        result['status'] = 'pending'
        if self.count>=2 and seconds-self.pending_since+1e-9 >= self.confirm_seconds:
            self.label,self.last_seen,self.confirmed_at = label,seconds,seconds
            self.pending,self.count = 'unknown',0
            result.update(label=label,confidence=observation['confidence'],status='confirmed',
                          last_observed_seconds=seconds,confirmed_at=seconds,age_seconds=0.)
        return result
