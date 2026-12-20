# Kế hoạch nghiên cứu: An toàn từ reward hay từ ràng buộc tường minh?

**Project:** Safe and Efficient Autonomous Driving with Deep RL (RLOC project 1)
**Môi trường:** Gymnasium HighwayEnv, `highway-v0`
**Thuật toán:** Double DQN (value-based) và PPO (policy-based)
**Ngày lập:** 04/12/2026
**Cập nhật 04/12/2026:**
- Thêm Mục 5.5 (Thiết kế MDP và các lựa chọn thay thế) và Mục 5.6 (Nhật ký thiết kế), sau khi đối chiếu với báo cáo ramp metering RLOC 2023-2024.
- Thêm kết quả headline (Bảng T0).
- Thêm quy tắc về loss ở Mục 9.
- Cập nhật dàn ý báo cáo và checklist.
- Tạo tệp kèm `design_log.md`.

> **Tài liệu lịch sử, viết ngày 04/12/2026 trước khi hiệu chỉnh.** Chỗ nào khác thì `configs/*.yaml` và `design_log.md` (D1–D17) là bản đúng. Giá trị cuối cùng: mật độ 0,5 / 1,0 / 1,25 với 30 / 45 / 70 xe; 200 000 bước; E2 có 5 seed (40 run); E4b có 20 run; tổng 149 run và 2 run TIMING; quy tắc của H1b, H2, H3a theo D8–D10; khi train cùng shield, buffer lưu hành động tác tử *đề nghị*, không phải hành động sau shield; IQM và bootstrap tự cài, không dùng `rliable`.

> Tài liệu này là kế hoạch làm việc. Mỗi phần có mục "Đầu ra" để biết khi nào xong. Các con số thời gian và ngưỡng là đề xuất ban đầu, phải chốt lại sau khi chạy thử.

---

## Mục lục

1. [Tóm tắt](#1-tóm-tắt)
2. [Câu hỏi nghiên cứu và lý do chọn](#2-câu-hỏi-nghiên-cứu-và-lý-do-chọn)
3. [Giả thuyết](#3-giả-thuyết)
4. [Đối chiếu với yêu cầu của đề](#4-đối-chiếu-với-yêu-cầu-của-đề)
5. [Thiết lập môi trường](#5-thiết-lập-môi-trường)
6. [Định nghĩa chỉ số](#6-định-nghĩa-chỉ-số)
7. [Lộ trình theo bước](#7-lộ-trình-theo-bước)
8. [Ma trận thí nghiệm và ngân sách](#8-ma-trận-thí-nghiệm-và-ngân-sách)
9. [Giao thức thống kê](#9-giao-thức-thống-kê)
10. [Danh sách hình và bảng](#10-danh-sách-hình-và-bảng)
11. [Dàn ý báo cáo](#11-dàn-ý-báo-cáo)
12. [Ưu tiên khi thiếu thời gian](#12-ưu-tiên-khi-thiếu-thời-gian)
13. [Rủi ro và cách xử lý](#13-rủi-ro-và-cách-xử-lý)
14. [Tài liệu cần đọc](#14-tài-liệu-cần-đọc)
15. [Cấu trúc thư mục code đề xuất](#15-cấu-trúc-thư-mục-code-đề-xuất)
16. [Checklist nộp bài](#16-checklist-nộp-bài)

---

## 1. Tóm tắt

Project không dừng ở việc "chạy DDQN và PPO rồi so sánh". Nó đặt một câu hỏi duy nhất và dùng mọi yêu cầu của đề để trả lời câu hỏi đó:

> **An toàn nên đến từ reward hay từ một cơ chế ràng buộc tường minh? Mỗi cách giữ được đến đâu khi mật độ giao thông thay đổi, với Double DQN so với PPO?**

Ba nhánh thí nghiệm:

- **Reward:** các reward A/B/C và phần quét trọng số phạt va chạm cho ra một đường đánh đổi tốc độ–an toàn.
- **Mật độ:** train ở một mật độ rồi test ở mật độ khác để đo khả năng tổng quát hoá.
- **Shield TTC:** một lớp chặn hành động nguy hiểm, so với cách lấy an toàn bằng reward.

Đóng góp mong đợi: một bằng chứng thực nghiệm có kiểm soát, cho thấy giới hạn của an toàn dựa trên reward (đề đã gợi ý điểm này) và cái giá của cơ chế thay thế.

---

## 2. Câu hỏi nghiên cứu và lý do chọn

### 2.1 Câu hỏi chính

**RQ:** Với cùng ngân sách huấn luyện, an toàn (tỉ lệ va chạm, near-collision) thu được bằng thiết kế reward có tốt và bền vững bằng an toàn thu được từ shield TTC tường minh không? Câu trả lời có khác giữa Double DQN và PPO không?

### 2.2 Câu hỏi phụ

- **RQ1:** Thay đổi reward có tạo khác biệt hành vi thật không, hay chỉ đổi giá trị return?
- **RQ2:** Policy học ở một mật độ có giữ được an toàn ở mật độ chưa thấy không?
- **RQ3:** Shield giảm va chạm bao nhiêu, và làm xe chậm, bảo thủ hơn bao nhiêu?
- **RQ4:** DDQN và PPO khác nhau thế nào về hội tụ, độ ổn định giữa seed, chi phí tính toán và độ nhạy với reward?

### 2.3 Lý do chọn

1. **Đề đã gợi.** Đề viết: *"a large collision penalty does not, by itself, guarantee collision avoidance"*. Kế hoạch này biến câu đó thành giả thuyết kiểm chứng được.
2. **Có nền tài liệu rõ.**
   - Knox et al. (2023) chỉ ra lỗi phổ biến trong reward của các bài RL lái xe, kèm 8 sanity check.
   - Kamran et al. (2022) chỉ ra reward chỉnh tay cho một điều kiện giao thông có thể không còn tối ưu khi động lực giao thông đổi, và đề xuất constrained RL.
   - Alshiekh et al. (2018) đưa ra khung shielding cho safe RL.
3. **So sánh công bằng.** Chọn **shield** thay vì PPO-Lagrangian vì không gian hành động là meta-action rời rạc. Shield áp dụng giống hệt cho DDQN và PPO. Lagrangian tự nhiên với PPO nhưng gượng với DDQN, sẽ làm lệch phép so sánh hai họ thuật toán. *Lý do này cần nêu trong báo cáo.*
4. **Vừa sức.** Phần lớn thí nghiệm dùng lại các policy đã train; shield chế độ test-only không cần train lại.

---

## 3. Giả thuyết

> Ghi giả thuyết **trước** khi chạy. Giả thuyết bị bác bỏ vẫn báo cáo đầy đủ.

| Mã | Giả thuyết | Cách kiểm | Bác bỏ khi |
|---|---|---|---|
| **H1a** | Tăng trọng số phạt va chạm làm giảm tỉ lệ va chạm, nhưng mức giảm nhỏ dần và tốc độ trung bình giảm theo. | Quét trọng số, vẽ đường tốc độ – va chạm. | Va chạm không giảm, hoặc tốc độ không đổi. |
| **H1b** | Giữa các reward khác nhau, return cao hơn không chắc ứng với hành vi an toàn hơn. | So thứ hạng theo return và theo tỉ lệ va chạm. | Hai thứ hạng trùng nhau ở mọi cấu hình. |
| **H2** | Policy train ở mật độ trung bình có tỉ lệ va chạm tăng rõ khi test ở mật độ cao, với mọi reward. | Ma trận train × test mật độ. | Khoảng tin cậy ở mật độ cao chồng lên mật độ trung bình. |
| **H3a** | Shield TTC giữ tỉ lệ va chạm thấp ở mọi mật độ, thấp hơn reward B. | So shield với reward B trên cả ba mật độ. | Shield không giảm va chạm đáng kể. |
| **H3b** | Shield làm giảm tốc độ, và cái giá này tăng theo mật độ. | Tỉ lệ can thiệp và tốc độ theo mật độ. | Tỉ lệ can thiệp không tăng theo mật độ. |
| **Q4** | *(Câu hỏi mở, không đoán trước.)* DDQN và PPO khác nhau về độ ổn định giữa seed và độ nhạy reward. | IQM + CI, độ rộng CI giữa các seed. | — |

---

## 4. Đối chiếu với yêu cầu của đề

| Yêu cầu trong đề | Phần thực hiện trong kế hoạch |
|---|---|
| Cài đặt, hiểu observation/action/termination/reward | Bước 0 |
| Baseline ngẫu nhiên hoặc đơn giản | Bước 0 |
| Cài DDQN (replay, target network) | Bước 1 |
| Cài PPO (actor-critic, advantage) | Bước 1 |
| Đánh giá trên episode riêng, nhiều seed | Bước 2, Mục 9 |
| 1. Value-based vs policy-based | Bước 1–6, RQ4 |
| 2. Learning curves, variability | Bước 1, Hình F1 |
| 3. Driving efficiency | Mục 6 |
| 4. Safety, near-collision | Mục 6 (TTC) |
| 5. Reward design | Bước 3 |
| 6. Traffic density | Bước 4 |
| 7. Hyper-parameter sensitivity | Bước 6 |
| 8. Qualitative behavior | Bước 7 |
| 9. Computational efficiency | Mục 6 |
| 10. Critical discussion | Bước 8 + Mục 11 |
| Deliverables: report, code, plots, video, discussion | Mục 16 |

**Phần vượt yêu cầu:** shield TTC (Bước 5), sanity check reward theo Knox (Bước 3), phân loại ca thất bại có đếm số (Bước 7), báo cáo IQM + bootstrap CI (Mục 9).

---

## 5. Thiết lập môi trường

### 5.1 Config cơ sở

> Kiểm tra lại tên khoá theo phiên bản `highway-env` đang cài (`print(env.unwrapped.config)`), vì có thể đổi giữa các phiên bản.

```python
BASE_CONFIG = {
    "observation": {
        "type": "Kinematics",
        "vehicles_count": 5,          # ego + 4 xe gần nhất (mặc định)
        "features": ["presence", "x", "y", "vx", "vy"],
        "absolute": False,
        "normalize": True,
    },
    "action": {"type": "DiscreteMetaAction"},
    "lanes_count": 4,
    "duration": 40,                   # giây mô phỏng mỗi episode
    "vehicles_count": 50,
    "vehicles_density": 1.0,          # trục mật độ chính
    "collision_reward": -1,
    "high_speed_reward": 0.4,
    "right_lane_reward": 0.1,
    "lane_change_reward": 0,
    "reward_speed_range": [20, 30],
    "normalize_reward": True,
}
```

Việc cần làm ở bước này:
- In và lưu `env.unwrapped.config` thật vào `results/env_config.json`.
- Ghi chú phiên bản `gymnasium` và `highway-env`.

### 5.2 Không gian hành động (`DiscreteMetaAction`)

| Chỉ số | Hành động | Cần kiểm |
|---|---|---|
| 0 | `LANE_LEFT` | Có bị bỏ qua khi đang ở làn trái cùng không? |
| 1 | `IDLE` | Giữ làn và tốc độ mục tiêu? |
| 2 | `LANE_RIGHT` | Như trên với làn phải. |
| 3 | `FASTER` | Tăng tốc độ mục tiêu lên mức nào? |
| 4 | `SLOWER` | Giảm tốc độ mục tiêu xuống mức nào? |

Kiểm bằng cách: chạy từng hành động lặp lại vài bước, ghi lại làn và vận tốc. Đề yêu cầu *"verify the action semantics"*.

### 5.3 Ba mức mật độ

| Mức | `vehicles_density` | `vehicles_count` |
|---|---|---|
| Thấp | 0.5 | 30 |
| Trung bình (train mặc định) | 1.0 | 50 |
| Cao | 1.5–2.0 | 70 |

Các giá trị chỉ là điểm khởi đầu. Chốt sau Bước 0 bằng cách đo khoảng cách trung bình tới xe phía trước ở mỗi mức. Ba mức phải khác nhau rõ, nếu không thì giãn khoảng cách giữa các mức.

### 5.4 Ba reward theo đề

Reward cài như wrapper ngoài môi trường, đọc thông tin từ `info` và `env.unwrapped.vehicle`, để mọi reward dùng chung một môi trường.

| Reward | Thành phần | Trọng số khởi đầu (sẽ chỉnh) |
|---|---|---|
| **Default** | Reward gốc của highway-env | Theo config |
| **A – Efficiency** | Tốc độ chuẩn hoá + tiến độ, phạt va chạm | speed 1.0, progress 0.5, collision −1 |
| **B – Safety** | Phạt va chạm mạnh, phạt TTC thấp, phạt đổi làn | speed 0.3, collision −5, TTC −0.5, lane change −0.1 |
| **C – Balanced** | Tốc độ + an toàn + độ êm (phạt đổi làn liên tục, phạt giật tốc) | speed 0.6, collision −2, TTC −0.2, lane change −0.05, jerk −0.05 |

Lưu ý thiết kế:
- Chuẩn hoá reward về cùng khoảng giá trị giữa các cấu hình, nếu không thì so return giữa chúng là vô nghĩa. Ghi rõ điều này trong báo cáo.
- Ghi công thức đầy đủ của từng reward vào báo cáo.

### 5.5 Thiết kế MDP và các lựa chọn thay thế

> Mục này trở thành một phần riêng trong báo cáo (Mục 11, phần 3b). Mỗi thành phần của MDP đều nêu: các phương án có thể, ưu nhược điểm, phương án chọn, lý do chọn. Thầy đánh giá cao việc thấy được phương án đã bị loại và vì sao.

#### 5.5.1 Observation

| Phương án (highway-env) | Nội dung | Ưu | Nhược |
|---|---|---|---|
| **`Kinematics`** (chọn) | Ma trận V×F: V xe gần nhất, đặc trưng `presence, x, y, vx, vy` | Nhỏ gọn, MLP đủ dùng, train nhanh, dễ diễn giải | Số xe cố định; thứ tự xe có thể đổi giữa các bước; xe ngoài V bị bỏ qua |
| `OccupancyGrid` | Lưới quanh ego, mỗi ô chứa presence/vận tốc | Không phụ thuộc thứ tự xe, giữ cấu trúc không gian | Cần CNN hoặc làm phẳng; tốn hơn; phải chọn kích thước ô |
| `GrayscaleObservation` | Ảnh xếp chồng nhiều khung | Gần với cảm biến thật | Train chậm hơn nhiều, cần CNN, khó so công bằng với ngân sách nhỏ |
| `TimeToCollision` | Lưới TTC theo làn và tốc độ | Mã hoá trực tiếp rủi ro | Mất thông tin vị trí chi tiết; trùng với cái ta muốn đo, dễ làm lẫn biến |

**Lý do chọn `Kinematics`:**
- Là mặc định của `highway-v0` (đề cho phép dùng mặc định).
- Ngân sách tính toán hạn chế, và trọng tâm của project là reward/an toàn, không phải biểu diễn.

**Các tham số cần ghi trong báo cáo:**
- `vehicles_count` của observation (số xe quan sát)
- `absolute`
- `normalize`
- `order` (cách sắp thứ tự xe)

**Thí nghiệm phụ (P4, nếu còn thời gian):** `Kinematics` so với `OccupancyGrid`, chỉ DDQN, reward C, 3 seed. Câu hỏi: kết luận về an toàn có phụ thuộc biểu diễn không?

#### 5.5.2 Action

| Phương án | Nội dung | Ưu | Nhược |
|---|---|---|---|
| **`DiscreteMetaAction`** (chọn) | 5 hành động cấp cao, bộ điều khiển cấp thấp lo phần lái/ga | Phù hợp với cả DDQN (cần rời rạc) và PPO; shield dễ cài | Mất khả năng điều khiển mịn; tốc độ mục tiêu chỉ có vài mức |
| `ContinuousAction` | Gia tốc và góc lái liên tục | Điều khiển mịn, gần thực tế | DDQN không dùng trực tiếp được → không so công bằng; khó train hơn |
| `DiscreteAction` | Rời rạc hoá gia tốc × góc lái | Dùng được với DDQN | Không gian hành động lớn; vẫn phải tự lo giữ làn |

**Lý do chọn `DiscreteMetaAction`:**
- Là điều kiện cần để so DDQN và PPO **trên cùng một không gian hành động**. Đây là lập luận quan trọng nhất của mục này.
- Đồng thời là cơ sở để shield áp dụng giống nhau cho cả hai thuật toán (Mục 2.3).

**Cần ghi rõ trong báo cáo:**
- Các mức `target_speeds`
- `policy_frequency` (số quyết định mỗi giây)
- `simulation_frequency`

#### 5.5.3 Reward

| Phương án | Ưu | Nhược |
|---|---|---|
| Chỉnh trọng số trong config gốc | Đơn giản, không cần code | Chỉ chỉnh được các thành phần có sẵn; không có TTC, độ êm |
| **Wrapper reward riêng** (chọn) | Thêm được TTC, phạt đổi làn liên tục, độ giật; mọi reward dùng chung một env | Phải tự kiểm tra cài đúng (unit test) |
| Reward thưa (chỉ cuối episode) | Ít thiên lệch do thiết kế | Học rất chậm với ngân sách nhỏ |

**Các điểm thiết kế cần trình bày:**
- Reward theo từng bước hay theo tiến độ
- Chuẩn hoá về khoảng nào
- Va chạm vừa phạt vừa kết thúc episode (hai cơ chế cộng dồn)
- Kết quả sanity check theo Knox (Bước 3a)

#### 5.5.4 Kết thúc episode và horizon

| Lựa chọn | Mặc định | Cần cân nhắc |
|---|---|---|
| Kết thúc khi va chạm | Có | Giữ nguyên: đây là định nghĩa thất bại |
| `duration` | 40 s | Ngắn thì train nhanh nhưng ít tình huống; ghi rõ số bước quyết định mỗi episode = `duration × policy_frequency` |
| Truncation khi hết giờ | Có | **Phân biệt `terminated` và `truncated`** khi tính target DDQN và GAE của PPO: khi hết giờ vẫn phải bootstrap giá trị trạng thái cuối. Lỗi phổ biến, nên nêu trong báo cáo |
| `offroad_terminal` | Tuỳ phiên bản | Kiểm và ghi lại |

#### 5.5.5 Hệ số chiết khấu γ

- Với `policy_frequency = 1` Hz, γ = 0.9 tương ứng tầm nhìn hiệu dụng khoảng 1/(1−γ) = 10 bước ≈ 10 s.
- γ = 0.99 tương ứng khoảng 100 bước, dài hơn cả một episode 40 s.
- Nêu lập luận này khi chọn γ mặc định. Kiểm lại bằng thí nghiệm độ nhạy (Bước 6).

### 5.6 Nhật ký thiết kế

Báo cáo tốt không chỉ trình bày cấu hình cuối cùng mà còn cho thấy **quá trình đi đến nó**: thử phiên bản đầu, quan sát vấn đề, sửa, rồi kiểm lại.

**Quy tắc:**
1. Mỗi khi đổi reward, observation, action, config môi trường hoặc siêu tham số mặc định, ghi một dòng vào `ideas/design_log.md` **ngay lúc đổi**. Không ghi lại sau.
2. Mỗi dòng có: mã thay đổi, ngày, cái gì đổi, **bằng chứng dẫn đến thay đổi** (hình, chỉ số, video, run ID), kết quả sau khi đổi.
3. Giữ lại code và kết quả của phiên bản cũ (tag git hoặc thư mục `results/` riêng), không ghi đè.
4. Thay đổi quan trọng phải được kể lại trong báo cáo (Mục 11, phần 7). Mục tiêu là 2–4 thay đổi có câu chuyện rõ.

**Ví dụ về những thay đổi đáng kể lại** (giả định, chỉ để minh hoạ dạng câu chuyện):
- "Reward B phiên bản 1 phạt va chạm −5 nhưng mọi bước đều cho reward dương → agent học chạy rất chậm để sống lâu. Thêm thành phần tiến độ, agent chạy nhanh hơn mà va chạm không tăng."
- "Tính TTC từ observation chuẩn hoá cho giá trị sai ở mật độ cao vì không denormalize → chuyển sang đọc trực tiếp từ `road.vehicles`."

Mẫu bảng ở trong `design_log.md`.

---

## 6. Định nghĩa chỉ số

Mọi chỉ số tính trong **module đánh giá dùng chung**, trên episode đánh giá riêng với seed đánh giá cố định. Episode đánh giá không dùng để cập nhật tham số.

### 6.1 Hiệu quả

| Chỉ số | Định nghĩa |
|---|---|
| Tốc độ trung bình | Trung bình `ego.speed` qua các bước của episode (m/s) |
| Tiến độ | Quãng đường dọc làn đi được: `x_cuối − x_đầu` (m) |
| % hoàn thành | % episode chạy hết `duration` mà không kết thúc sớm |

### 6.2 An toàn

| Chỉ số | Định nghĩa |
|---|---|
| Tỉ lệ va chạm | % episode kết thúc do `ego.crashed` |
| % không va chạm | 100 − tỉ lệ va chạm |
| Near-collision | Số bước có TTC < ngưỡng, chuẩn hoá theo 100 bước |
| TTC nhỏ nhất | Trung bình qua các episode của TTC nhỏ nhất trong mỗi episode |

**Cách tính TTC** (với xe phía trước cùng làn):

```
gap   = (x_lead − x_ego) − L_xe        # L_xe: chiều dài xe, đọc từ vehicle.LENGTH
Δv    = v_ego − v_lead
TTC   = gap / Δv    nếu Δv > 0
      = ∞           nếu Δv ≤ 0          # không đang tiến lại gần
```

Cách làm:
- Lấy vị trí và vận tốc trực tiếp từ `env.unwrapped.road.vehicles` thay vì từ observation đã chuẩn hoá, để tránh sai do denormalize.
- Với shield: tính thêm TTC cho xe trước và xe sau ở **làn đích** khi xét đổi làn.
- **Ngưỡng TTC:** chọn theo tài liệu (Vogel 2003; Minderhoud & Bovy 2001). Đọc lại hai bài này để lấy ngưỡng và trích nguồn. Báo cáo thêm kết quả với 2 ngưỡng khác để chứng tỏ kết luận không phụ thuộc ngưỡng.

### 6.3 Hành vi

| Chỉ số | Định nghĩa |
|---|---|
| Số lần đổi làn / episode | Đếm số lần chỉ số làn thay đổi |
| Tỉ lệ đổi làn qua lại | Số lần đổi làn rồi quay lại làn cũ trong vòng N bước |
| Phân bố hành động | Tần suất từng meta-action |

### 6.4 Chi phí tính toán

| Chỉ số | Định nghĩa |
|---|---|
| Thời gian train | Wall-clock đến hết ngân sách bước |
| Bước đến ngưỡng | Số bước môi trường để IQM return đạt X% mức cuối |
| Thời gian suy luận | ms / hành động, đo trên cùng máy |

Ghi cấu hình máy (CPU/GPU) vào báo cáo.

### 6.5 Shield

| Chỉ số | Định nghĩa |
|---|---|
| Tỉ lệ can thiệp | % bước mà shield thay hành động của policy |
| Loại can thiệp | Phân bố theo hành động bị chặn (đổi làn, tăng tốc) |

---

## 7. Lộ trình theo bước

### Bước 0 – Môi trường và baseline

**Làm:**
- Cài `gymnasium`, `highway-env`; cố định phiên bản trong `requirements.txt`.
- In và lưu config, observation space, action space; xác định điều kiện kết thúc (va chạm, hết `duration`, ra khỏi đường nếu có).
- Kiểm ngữ nghĩa hành động (Mục 5.2).
- Điền bảng lựa chọn thiết kế MDP (Mục 5.5) với giá trị thật của config, mở `design_log.md` và ghi dòng D0 (cấu hình khởi đầu).
- Chạy thử 3 mức mật độ, đo khoảng cách trung bình tới xe trước để chốt Mục 5.3.
- Baseline:
  - **Random:** hành động ngẫu nhiên đều.
  - **Luật đơn giản:** luôn `IDLE`; thêm một luật "giảm tốc khi TTC thấp" nếu có thời gian.
- **Chạy thử đo thời gian:** 1 run DDQN và 1 run PPO với ~20k bước, đo bước/giây để tính ngân sách thật (Mục 8).

**Đầu ra:**
- `results/env_config.json`
- Bảng chỉ số của baseline ở 3 mật độ
- Con số bước/giây trên máy bạn

### Bước 1 – Cài thuật toán và kiểm tra đúng sai

**DDQN:**
- Mạng Q (MLP 2 tầng ẩn).
- Replay buffer.
- Target network: cập nhật cứng mỗi N bước hoặc mềm với τ.
- Mục tiêu Double DQN: `y = r + γ · Q_target(s', argmax_a Q_online(s', a))`.
- ε-greedy giảm tuyến tính.
- Huber loss, gradient clipping.

**PPO:**
- Actor-critic dùng chung thân hoặc tách riêng.
- GAE(λ).
- Clipped surrogate objective, value loss, entropy bonus.
- Nhiều epoch trên mỗi batch rollout, chuẩn hoá advantage.

**Kiểm tra đúng sai (bắt buộc trước khi sang highway):**
- Cả hai học được CartPole-v1 (return gần mức tối đa).
- Unit test: kích thước tensor, target DDQN dùng đúng mạng online để chọn hành động và mạng target để đánh giá, tỉ số PPO bằng 1 ở epoch đầu.
- Log: loss, Q trung bình (DDQN), KL xấp xỉ và tỉ lệ clip (PPO), entropy.

**Ngân sách:**
- **Cùng số bước môi trường** cho DDQN và PPO.
- Siêu tham số khởi đầu lấy từ tài liệu hoặc ví dụ của highway-env, ghi vào `configs/`.

**Đầu ra:**
- Code DDQN và PPO đã qua CartPole
- Learning curve trên highway với reward mặc định, 5 seed

### Bước 2 – Module đánh giá

**Làm:**
- `evaluate(policy, env_config, n_episodes, seeds) → dict chỉ số` theo Mục 6.
- Policy chạy ở chế độ tham lam (DDQN: argmax; PPO: hành động có xác suất cao nhất). Ghi rõ lựa chọn này.
- Đánh giá định kỳ trong lúc train (mỗi K bước) để có learning curve theo **chỉ số đánh giá**, không chỉ theo return lúc train.
- Lưu kết quả thô dạng CSV/JSON theo từng episode để tính thống kê sau.

**Đầu ra:**
- Module đánh giá đã test trên baseline
- Có số liệu chỉ số cho baseline (phần đầu của Bảng T1)

### Bước 3 – Nghiên cứu reward (H1a, H1b)

**3a. Sanity check reward trên giấy (theo Knox et al. 2023)**

Trước khi train, áp các câu hỏi sau cho từng reward và ghi kết quả vào bảng:
- Reward mỗi bước luôn dương? Nếu có thì kéo dài episode luôn có lợi, và va chạm sớm bị phạt gián tiếp.
- Reward mỗi bước có thể âm? Nếu có thì agent có thể học cách **kết thúc episode sớm** (cố tình va chạm).
- Có hành vi "đứng yên / chạy chậm" vẫn được reward cao không?
- Thứ tự ưu tiên ngầm định giữa các thành phần có hợp lý không? Ví dụ: một va chạm tương đương mấy giây chạy nhanh?
- Reward có phụ thuộc vào thông tin agent không quan sát được không?

> Đọc lại danh sách 8 sanity check gốc trong bài Knox và dùng đúng tên gọi trong báo cáo.

**3b. Train**
- Train DDQN và PPO với Default, A, B, C ở mật độ trung bình, 5 seed mỗi cấu hình.
- **Quét trọng số va chạm:** cố định các thành phần khác của C, đổi `w_collision` ∈ {−0.5, −1, −2, −5, −10}, 3 seed.

**3c. Phân tích**
- **Hình F2 (hình chính):** tốc độ trung bình (x) và tỉ lệ va chạm (y), mỗi điểm là một cấu hình, có thanh CI, tô màu theo thuật toán.
- **Hình F3:** return và tỉ lệ va chạm, kiểm H1b. Nhớ chuẩn hoá return.
- So hành vi: số lần đổi làn, phân bố hành động giữa A, B, C.

**3d. Lặp thiết kế reward**
- Nếu sanity check hoặc kết quả train cho thấy reward có lỗi (agent chạy chậm để sống lâu, tự va chạm sớm, đổi làn qua lại...), sửa reward và **ghi vào `design_log.md`** kèm bằng chứng.
- Giữ lại cả phiên bản trước và sau khi sửa. Hình "trước/sau" là một kết quả có giá trị trong báo cáo, không phải lỗi cần giấu.

**Đầu ra:**
- Bảng sanity check reward
- Hình F2, F3
- Kết luận H1a, H1b
- Các dòng tương ứng trong `design_log.md`

### Bước 4 – Dịch chuyển mật độ (H2)

**Làm:**
- Lấy policy đã train ở mật độ trung bình (Bước 3), đánh giá ở thấp, trung bình, cao. Không cần train lại.
- *(Nếu còn thời gian)* Train trên hỗn hợp mật độ: mỗi episode bốc ngẫu nhiên một mức. So với train một mật độ.
- *(Nếu còn thời gian)* Train ở mật độ thấp và cao để có ma trận 3×3 đầy đủ.

**Phân tích:**
- **Hình F4:** tỉ lệ va chạm theo mật độ test, mỗi đường là một (thuật toán, reward).
- **Bảng T2:** ma trận train × test.
- Câu hỏi phụ: reward nào bền nhất khi đổi mật độ? Thuật toán nào?

**Đầu ra:**
- Hình F4, Bảng T2
- Kết luận H2

### Bước 5 – Shield TTC (H3a, H3b)

**Logic shield** (đề xuất, chỉnh sau khi thử):

```
input: hành động a do policy chọn, trạng thái thật của road
if a là LANE_LEFT hoặc LANE_RIGHT:
    if làn đích có xe với TTC_trước < ngưỡng hoặc TTC_sau < ngưỡng hoặc gap < khoảng cách tối thiểu:
        a ← IDLE
if a là FASTER và TTC_trước < ngưỡng:
    a ← IDLE
if TTC_trước < ngưỡng_khẩn:          # ngưỡng thấp hơn
    a ← SLOWER
return a, (đã can thiệp?)
```

**Hai chế độ:**

| Chế độ | Ý nghĩa | Chi phí |
|---|---|---|
| **Test-only** | Policy train không có shield, chỉ bật shield khi đánh giá. Trả lời: shield có vá được policy sẵn có không? | Không cần train lại |
| **Train + test** | Bật shield cả khi train. Agent học trong môi trường đã an toàn hơn. Trả lời: học cùng shield có khác không? | Train thêm |

Chi tiết khi train + test:
- Transition lưu vào buffer dùng **hành động thật sự đã thực hiện**, tức hành động sau shield. Cân nhắc thêm một phạt nhỏ khi bị can thiệp.
- Nêu lựa chọn này trong báo cáo, vì nó ảnh hưởng tới off-policy (DDQN) và on-policy (PPO) theo cách khác nhau. Đây là một điểm thảo luận hay.

**So sánh chính:** reward Default/A kèm shield, so với reward B không shield, trên 3 mật độ.

**Phân tích:**
- **Hình F5:** tỉ lệ va chạm và tốc độ, theo mật độ, có và không có shield.
- **Hình F6:** tỉ lệ can thiệp theo mật độ (kiểm H3b).
- Có trường hợp nào shield vẫn để xảy ra va chạm không? Phân tích nguyên nhân: shield chỉ nhìn xe trước, xe khác cắt vào, v.v.

**Đầu ra:**
- Hình F5, F6
- Kết luận H3a, H3b

### Bước 6 – Thống kê và độ nhạy siêu tham số

**Làm:**
- Áp giao thức ở Mục 9 cho mọi bảng và hình.
- **Độ nhạy:** dùng reward C, mật độ trung bình, đổi từng tham số một, giữ nguyên các tham số khác:

| Thuật toán | Tham số | Giá trị |
|---|---|---|
| DDQN | learning rate | 1e-4, 5e-4, 1e-3 |
| DDQN | γ | 0.8, 0.9, 0.99 |
| DDQN | thời gian giảm ε | 10%, 30%, 50% tổng bước |
| PPO | learning rate | 1e-4, 3e-4, 1e-3 |
| PPO | γ | 0.8, 0.9, 0.99 |
| PPO | clip ε | 0.1, 0.2, 0.3 |

3 seed mỗi điểm.

**Phân tích:**
- **Hình F7:** chỉ số cuối theo từng giá trị tham số.
- Thuật toán nào nhạy hơn?
- Gợi ý thảo luận: γ thấp có thể đủ cho tác vụ cao tốc vì hệ quả ngắn hạn. Kiểm và nói rõ.

**Đầu ra:**
- Hình F7
- Bảng siêu tham số cuối cùng

### Bước 7 – Phân tích định tính

**Làm:**
- Quay video (`render_mode="rgb_array"` + ghi MP4) cho mỗi thuật toán × reward chính × mật độ: một episode tốt và mọi episode va chạm trong một bộ đánh giá.
- **Phân loại ca thất bại.** Đề xuất các nhóm, chỉnh sau khi xem video:
  - Đổi làn cắt mặt xe ở làn đích
  - Bám đuôi rồi không phanh kịp
  - Bị xe khác cắt vào (lỗi không thuộc ego)
  - Kẹt sau xe chậm (thất bại hiệu quả, không phải an toàn)
  - Đổi làn qua lại liên tục
- Đếm số ca theo nhóm cho từng cấu hình (Bảng T4).

**Đầu ra:**
- Video
- Bảng T4
- Một đoạn mô tả hành vi điển hình của mỗi thuật toán

### Bước 8 – Viết báo cáo

Theo Mục 11. Viết dần trong suốt quá trình, không dồn đến cuối:
- Phần phương pháp viết ngay sau Bước 2.
- Phần kết quả viết ngay sau từng bước.

---

## 8. Ma trận thí nghiệm và ngân sách

| ID | Thí nghiệm | Cấu hình | Seed | Số run train |
|---|---|---|---|---|
| E0 | Baseline | random, luật × 3 mật độ | 5 (đánh giá) | 0 |
| E1 | Reward chính | 2 thuật toán × 4 reward (Default, A, B, C) | 5 | 40 |
| E2 | Quét trọng số va chạm | 2 thuật toán × 5 trọng số | 3 | 30 |
| E3 | Mật độ (test) | dùng lại E1 × 3 mật độ test | — | 0 |
| E3b | Train hỗn hợp mật độ | 2 thuật toán × reward C | 5 | 10 |
| E4 | Shield test-only | dùng lại E1 | — | 0 |
| E4b | Shield train + test | 2 thuật toán × reward Default | 5 | 10 |
| E5 | Độ nhạy siêu tham số | 6 tham số × 3 giá trị | 3 | 54 |
| | | | **Tổng** | **~144** |

**Ước lượng thời gian:**
- Sau Bước 0 có bước/giây đo được. Thời gian ≈ 144 × số bước mỗi run ÷ (bước/giây × số run chạy song song).
- Nếu vượt quá thời gian có, cắt theo Mục 12. Giảm E5 và E2 trước.
- Chạy song song nhiều seed bằng nhiều tiến trình. Highway-env chủ yếu tốn CPU.

**Lưu ý:** E1 trùng một phần với E2 (khi trọng số trùng với reward C), nên có thể dùng lại.

---

## 9. Giao thức thống kê

Theo Henderson et al. (2018) và Agarwal et al. (2021):

1. **Seed:** tối thiểu 5 seed cho thí nghiệm chính, 3 cho phần quét. Seed train và seed đánh giá tách biệt và cố định, ghi trong config.
2. **Đánh giá:** mỗi policy chạy N = 50 episode đánh giá. Tăng N nếu tỉ lệ va chạm thấp, vì sự kiện hiếm cần nhiều mẫu.
3. **Tổng hợp:**
   - Báo cáo **IQM** (trung bình liên tứ phân vị) qua các seed, kèm **khoảng tin cậy bootstrap 95%** (thư viện `rliable`).
   - Báo cáo thêm trung bình ± độ lệch chuẩn để dễ so với bài khác.
   - Với tỉ lệ va chạm (dạng tỉ lệ), có thể dùng thêm khoảng tin cậy Wilson theo tổng số episode.
4. **So sánh hai cấu hình:** dùng **xác suất cải thiện** P(X > Y) của `rliable`, hoặc kiểm định Mann-Whitney U trên chỉ số theo seed. Chỉ nói "khác nhau" khi CI không chồng nhau hoặc kiểm định có ý nghĩa. Nêu rõ số seed nhỏ thì sức mạnh thống kê thấp (Colas et al. 2018).
5. **Learning curve:** đường IQM kèm dải CI, trục x là **số bước môi trường**, không phải số episode hay thời gian.
6. **Không chọn lọc:** báo cáo mọi seed đã chạy, kể cả seed hỏng. Nếu loại seed nào thì nói lý do.
7. **Ngang ngân sách tune:** DDQN và PPO được tune với cùng số lần thử, tránh thiên vị một bên (Eimer et al. 2023).
8. **Loss không phải bằng chứng hiệu quả:**
   - Với DQN, target thay đổi theo thời gian, nên loss giảm không chứng tỏ policy tốt hơn.
   - Với PPO, loss surrogate càng ít ý nghĩa.
   - Đường loss chỉ dùng để chẩn đoán (phát hiện phân kỳ, Q bùng nổ). Mọi kết luận về hiệu quả dựa trên **chỉ số đánh giá** ở episode riêng.
9. **Không đánh giá trên chính điều kiện đã train** khi nói về tổng quát hoá: mật độ test khác mật độ train, seed đánh giá khác seed train.

---

## 10. Danh sách hình và bảng

| Mã | Nội dung | Phục vụ |
|---|---|---|
| **T0** | **Kết quả headline:** cấu hình tốt nhất của mỗi thuật toán so với baseline luật đơn giản, ở 3 mật độ. Cột: tỉ lệ va chạm, tốc độ, near-collision, mức thay đổi % so với baseline, kèm CI | Câu mở đầu phần kết quả |
| F0 | Sơ đồ MDP: observation → agent → meta-action → (shield) → env → reward wrapper | Mục 5.5, phần 3b báo cáo |
| F1 | Learning curve DDQN vs PPO (reward Default), IQM + CI | Yêu cầu 1, 2 |
| **F2** | **Tốc độ – tỉ lệ va chạm theo cấu hình reward** (hình chính) | H1a |
| F3 | Return và tỉ lệ va chạm | H1b |
| F4 | Tỉ lệ va chạm theo mật độ test | H2 |
| F5 | Có và không có shield, theo mật độ | H3a |
| F6 | Tỉ lệ can thiệp của shield theo mật độ | H3b |
| F7 | Độ nhạy siêu tham số | Yêu cầu 7 |
| F8 | Phân bố hành động theo thuật toán × reward | Hành vi |
| T1 | Bảng tổng hợp mọi chỉ số, mọi cấu hình chính | Yêu cầu 3, 4 |
| T2 | Ma trận train × test mật độ | H2 |
| T3 | Chi phí tính toán | Yêu cầu 9 |
| T4 | Phân loại ca thất bại | Yêu cầu 8 |
| T5 | Bảng sanity check reward | H1 |
| T6 | Siêu tham số cuối cùng | Tái lập |

**Quy ước hình:**
- Cùng màu cho DDQN và PPO trong mọi hình.
- Trục có đơn vị.
- Chú thích ghi rõ số seed và loại khoảng tin cậy.

---

## 11. Dàn ý báo cáo

1. **Giới thiệu.** Bối cảnh; câu hỏi nghiên cứu (RQ); đóng góp; cấu trúc báo cáo.
2. **Liên quan.** Bốn đoạn ngắn:
   - RL ra quyết định trên cao tốc: Hoel 2018, Leurent, Park 2025
   - Thiết kế reward: Knox 2023, Abouelazm 2024
   - Safe RL, shielding: Alshiekh 2018, Mirchevska 2018, Kamran 2022
   - Đánh giá RL: Henderson 2018, Agarwal 2021
3. **Phát biểu bài toán.** MDP; observation, action, reward, termination của `highway-v0`.
   - **3b. Lựa chọn thiết kế MDP** (theo Mục 5.5): với từng thành phần, phương án thay thế, phương án chọn và lý do. Hình F0.
4. **Phương pháp.**
   - 4.1 DDQN
   - 4.2 PPO
   - 4.3 Các reward
   - 4.4 Shield TTC
   - 4.5 Chỉ số và giao thức đánh giá
5. **Thiết lập thí nghiệm.** Ma trận thí nghiệm, siêu tham số, phần cứng, ngân sách.
6. **Kết quả.** Mỗi mục ứng với một giả thuyết:
   - 6.0 Kết quả headline (Bảng T0): một câu tóm tắt dạng "so với baseline, cấu hình X giảm Y% va chạm [CI], tốc độ thay đổi Z%"
   - 6.1 So sánh DDQN và PPO
   - 6.2 Reward (H1)
   - 6.3 Mật độ (H2)
   - 6.4 Shield (H3)
   - 6.5 Độ nhạy siêu tham số
   - 6.6 Phân tích định tính
7. **Thảo luận.**
   - **Quá trình lặp thiết kế:** 2–4 thay đổi quan trọng từ `design_log.md`, mỗi thay đổi kể theo dạng "thấy gì → vì sao → sửa gì → kết quả"
   - Trả lời RQ
   - Vì sao reward không đủ đảm bảo an toàn
   - Cái giá của shield
   - Khác biệt value-based và policy-based
8. **Giới hạn.** Ví dụ:
   - Một kịch bản duy nhất
   - Xe xung quanh dùng IDM/MOBIL đơn giản
   - Shield luật tay, chỉ xét một số xe
   - Số seed hạn chế
   - Chưa tune đầy đủ
9. **Hướng mở rộng.**
   - Constrained RL (PPO-Lagrangian) với TTC làm cost
   - Critic dạng phân phối, CVaR
   - Domain randomization theo mật độ và độ hung hăng của tài xế
   - Đánh giá trên `merge-v0` / `roundabout-v0`
10. **Tái lập.** Cách chạy code, phiên bản thư viện, seed.

**Mẹo:**
- Mỗi mục kết quả mở đầu bằng **một câu kết luận**, rồi mới đến hình.
- Mọi khẳng định trong thảo luận đều trỏ về một hình hoặc bảng.

---

## 12. Ưu tiên khi thiếu thời gian

| Mức | Nội dung | Ghi chú |
|---|---|---|
| **P0 – bắt buộc** | Bước 0–2; E1 với Default + B; F1, T1, T3 | Đủ phần bắt buộc tối thiểu của đề |
| **P1 – lõi nghiên cứu** | E1 đầy đủ A/B/C; E3 (test mật độ); F2, F3, F4; sanity check reward | Trả lời H1, H2 |
| **P2 – đóng góp nổi bật** | E4 shield test-only; F5, F6 | Trả lời H3. Rẻ vì không train lại |
| **P3 – củng cố** | E5 rút gọn (1 tham số / thuật toán); phân loại thất bại | Đề yêu cầu độ nhạy, làm tối thiểu |
| **P4 – nếu còn thời gian** | E2 quét trọng số; E3b train hỗn hợp; E4b shield khi train | Tăng độ sâu |

---

## 13. Rủi ro và cách xử lý

| Rủi ro | Dấu hiệu | Xử lý |
|---|---|---|
| Tự cài DDQN/PPO có lỗi | Không học được CartPole | Đối chiếu từng bước với tài liệu gốc (Mnih 2015, van Hasselt 2016, Schulman 2017); so với Stable-Baselines3 làm mốc tham chiếu (không dùng làm kết quả chính) |
| Train quá chậm | Bước/giây thấp ở Bước 0 | Giảm `duration`, giảm số xe, dùng nhiều tiến trình, cắt theo Mục 12 |
| Agent học "đứng yên" hoặc tự va chạm sớm | Tốc độ rất thấp hoặc episode rất ngắn | Đây là phát hiện đáng báo cáo (liên quan Knox). Sau đó sửa reward và ghi lại cả hai phiên bản |
| Ba mức mật độ không khác nhau rõ | Chỉ số baseline gần như nhau | Giãn khoảng giá trị mật độ |
| Tỉ lệ va chạm quá thấp, không so được | Gần 0% ở mọi cấu hình | Tăng mật độ đánh giá, tăng số episode, dựa nhiều hơn vào near-collision |
| Shield quá bảo thủ | Tỉ lệ can thiệp rất cao, xe gần như không đổi làn | Báo cáo như kết quả H3b; thử ngưỡng thấp hơn |
| Kết quả ngược giả thuyết | — | Báo cáo trung thực, phân tích nguyên nhân. Kết quả âm có giải thích tốt vẫn thể hiện năng lực nghiên cứu |
| Khác biệt DDQN và PPO do siêu tham số chứ không do thuật toán | CI rất rộng, nhạy siêu tham số | Ngang ngân sách tune (Mục 9, ý 7), nói rõ trong giới hạn |

---

## 14. Tài liệu cần đọc

Các bài dưới đây đều có trong danh sách tổng hợp 66 bài (`download_papers.py`, số thứ tự trong ngoặc), trừ những bài ghi khác.

**Đọc kỹ (nền tảng trực tiếp):**

| Bài | Dùng cho |
|---|---|
| Knox et al. 2023, *Reward (Mis)design for Autonomous Driving* (#38) | Bước 3, khung sanity check |
| Kamran et al. 2022, *A Modern Perspective on Safe Automated Driving … Constrained RL* (#27) | Động lực H2, H3; hướng mở rộng |
| Alshiekh et al. 2018, *Safe RL via Shielding* (#24) | Khung shield |
| Mirchevska et al. 2018, *High-level Decision Making for Safe and Reasonable Lane Changing* (#06) | DQN + kiểm chứng an toàn khi đổi làn, gần với shield của mình |
| Agarwal et al. 2021, *Deep RL at the Edge of the Statistical Precipice* (#56) | Mục 9 |
| Henderson et al. 2018, *Deep RL That Matters* (#55) | Mục 9 |
| Park et al. 2025, *Impact of Traffic Density on RL-Based Autonomous Driving* (#12) | Kết quả trước để so sánh, Bước 4 |

**Đọc để lấy định nghĩa, trích dẫn:**

| Bài | Dùng cho |
|---|---|
| Mnih et al. 2015 (#01), Schulman et al. 2017 – PPO (#02), Schulman et al. 2016 – GAE (#03) | Phương pháp |
| van Hasselt et al. 2016, *Deep RL with Double Q-learning* | Double DQN (**chưa có trong danh sách**, cần thêm) |
| Leurent & Mercat 2019 (#05) và tài liệu highway-env | Môi trường |
| Hoel et al. 2018 (#04) | DDQN cho ra quyết định trên cao tốc |
| Vogel 2003 (#59), Minderhoud & Bovy 2001 (#60) | Định nghĩa và ngưỡng TTC |
| Colas et al. 2018 (#57), Eimer et al. 2023 (#66) | Số seed, tune siêu tham số |
| Abouelazm et al. 2024 (#40) | Tổng quan reward cho lái xe |

**Từ Connected Papers (chưa có trong danh sách, chưa xác minh nội dung):**
- Kamran et al. 2021, *Minimizing Safety Interference for Safe and Comfortable Automated Driving with Distributional RL*: liên quan trực tiếp tới tỉ lệ can thiệp của shield.
- Booth et al. 2023, *The Perils of Trial-and-Error Reward Design*: bổ sung cho Knox, nói về việc chỉnh reward kiểu thử-sai.
- Stooke et al. 2020, *Responsive Safety in RL by PID Lagrangian Methods*: cho phần hướng mở rộng.

> Các mô tả ở trên dựa trên tóm tắt và ghi chú, chưa đọc toàn văn. Đọc lại trước khi trích làm luận điểm.

### 14.1 Danh sách bài cần tải xuống

**Cách tải:** `python download_papers.py email_cua_ban@... --priority N`, chạy trong thư mục `m2_rl_project`.
- `N = 1`: chỉ tải nhóm P1.
- `N = 2`: P1 + P2.
- `N = 3`: P1 + P2 + P3.
- Bỏ `--priority` để tải cả 70 bài.

Tệp lưu vào `papers/` với tên `<STT>_<Tác giả><Năm>.pdf`. Bài không tải được ghi vào `MISSING.txt`.

**Cột "Truy cập":**
- **arXiv**: script tải được trực tiếp.
- **Open access**: có thể tải qua Unpaywall; nếu không được thì tải tay từ trang nhà xuất bản.
- **Thư viện trường**: bài trả phí (IEEE, Elsevier, ACM...). Tải qua tài khoản thư viện trường (đăng nhập proxy hoặc mạng trường) bằng link DOI.

> Sau khi tải, **mở từng PDF kiểm tra tiêu đề**. Script chỉ kiểm tệp có phải PDF, không kiểm có đúng bài. Đặc biệt kiểm #67, #68: arXiv ID và DOI của hai bài này tôi thêm từ trí nhớ, chưa xác minh trên Crossref/arXiv.

#### P1 – Tải và đọc kỹ trước (8 bài)

| STT | Bài | Dùng cho | Truy cập | Link |
|---|---|---|---|---|
| 38 | Knox et al. 2023, *Reward (Mis)design for Autonomous Driving* | Bước 3, sanity check reward | arXiv | arxiv.org/abs/2104.13906 |
| 27 | Kamran et al. 2022, *A Modern Perspective on Safe Automated Driving … Constrained RL* | Động lực H2, H3 | Thư viện trường | doi.org/10.1109/ITSC55140.2022.9921907 |
| 24 | Alshiekh et al. 2018, *Safe Reinforcement Learning via Shielding* | Khung shield (Bước 5) | arXiv | arxiv.org/abs/1708.08611 |
| 06 | Mirchevska et al. 2018, *High-level Decision Making for Safe and Reasonable Autonomous Lane Changing using RL* | DQN + kiểm chứng an toàn khi đổi làn | Thư viện trường | doi.org/10.1109/ITSC.2018.8569448 |
| 56 | Agarwal et al. 2021, *Deep RL at the Edge of the Statistical Precipice* | Mục 9, IQM + CI | arXiv | arxiv.org/abs/2108.13264 |
| 55 | Henderson et al. 2018, *Deep Reinforcement Learning That Matters* | Mục 9, seed và tái lập | arXiv | arxiv.org/abs/1709.06560 |
| 12 | Park, Ajani & Mallipeddi 2025, *Impact of Traffic Density on RL-Based Autonomous Driving* | Kết quả trước để so, Bước 4 | Thư viện trường | doi.org/10.1109/ICTC66702.2025.11388183 |
| 67 | van Hasselt, Guez & Silver 2016, *Deep Reinforcement Learning with Double Q-learning* | Phương pháp DDQN. **Bài mới**, chưa có trong 66 bài | arXiv | arxiv.org/abs/1509.06461 |

#### P2 – Định nghĩa, phương pháp, trích dẫn (10 bài)

| STT | Bài | Dùng cho | Truy cập | Link |
|---|---|---|---|---|
| 01 | Mnih et al. 2015, *Human-level control through deep RL* | Phương pháp DQN | Thư viện trường | doi.org/10.1038/nature14236 |
| 02 | Schulman et al. 2017, *Proximal Policy Optimization Algorithms* | Phương pháp PPO | arXiv | arxiv.org/abs/1707.06347 |
| 03 | Schulman et al. 2016, *Generalized Advantage Estimation* | GAE trong PPO | arXiv | arxiv.org/abs/1506.02438 |
| 04 | Hoel, Wolff & Laine 2018, *Automated Speed and Lane Change Decision Making using Deep RL* | DDQN cho ra quyết định cao tốc | arXiv | arxiv.org/abs/1803.10056 |
| 05 | Leurent & Mercat 2019, *Social Attention for Autonomous Decision-Making in Dense Traffic* | Tác giả highway-env | arXiv | arxiv.org/abs/1911.12250 |
| 59 | Vogel 2003, *A comparison of headway and time to collision as safety indicators* | Định nghĩa và ngưỡng TTC | Thư viện trường | doi.org/10.1016/S0001-4575(02)00022-2 |
| 60 | Minderhoud & Bovy 2001, *Extended time-to-collision measures* | TTC, TET, TIT | Thư viện trường | doi.org/10.1016/S0001-4575(00)00019-1 |
| 57 | Colas, Sigaud & Oudeyer 2018, *How Many Random Seeds?* | Số seed, sức mạnh thống kê | arXiv | arxiv.org/abs/1806.08295 |
| 66 | Eimer, Lindauer & Raileanu 2023, *Hyperparameters in RL and How To Tune Them* | Ngang ngân sách tune, Bước 6 | arXiv | arxiv.org/abs/2306.01324 |
| 40 | Abouelazm, Michel & Zöllner 2024, *A Review of Reward Functions for RL in Autonomous Driving* | Tổng quan reward | arXiv | arxiv.org/abs/2405.01440 |

Ngoài ra cần trích **tài liệu highway-env** (Leurent, 2018, GitHub `Farama-Foundation/HighwayEnv` và trang tài liệu chính thức). Đây là phần mềm, không có PDF để tải; trích theo hướng dẫn citation trong repo.

#### P3 – Mở rộng và tham khảo thêm (13 bài)

| STT | Bài | Dùng cho | Truy cập | Link |
|---|---|---|---|---|
| 25 | Achiam et al. 2017, *Constrained Policy Optimization* | Hướng mở rộng constrained RL | arXiv | arxiv.org/abs/1705.10528 |
| 68 | Stooke, Achiam & Abbeel 2020, *Responsive Safety in RL by PID Lagrangian Methods* | Hướng mở rộng. **Bài mới** (Connected Papers) | arXiv | arxiv.org/abs/2007.03964 |
| 26 | Krasowski, Wang & Althoff 2020, *Safe RL for Autonomous Lane Changing Using Set-Based Prediction* | Shield đổi làn, so sánh với shield luật tay | Thư viện trường | doi.org/10.1109/ITSC45102.2020.9294259 |
| 31 | Krasowski et al. 2023, *Provably Safe RL: Conceptual Analysis, Survey, and Benchmarking* | Khung phân loại shield / action masking | arXiv | arxiv.org/abs/2205.06750 |
| 28 | Baheri et al. 2020, *Deep RL with Enhanced Safety for Autonomous Highway Driving* | Safe RL trên cao tốc | arXiv | arxiv.org/abs/1910.12905 |
| 69 | Kamran et al. 2021, *Minimizing Safety Interference for Safe and Comfortable Automated Driving with Distributional RL* | Tỉ lệ can thiệp của shield (H3b). **Bài mới** (Connected Papers) | Chưa rõ | Tìm theo tên (chưa có ID) |
| 70 | Booth et al. 2023, *The Perils of Trial-and-Error Reward Design* | Bổ sung Knox, phần lặp thiết kế reward. **Bài mới** (Connected Papers) | Chưa rõ | Tìm theo tên (chưa có ID) |
| 42 | Han et al. 2024, *Generating and Evolving Reward Functions for Highway Driving with LLMs* | highway-env + DQN + 3 mật độ, để so | arXiv | arxiv.org/abs/2406.10540 |
| 47 | Li, Peng et al. 2020, *PGDrive* | Overfit theo mật độ, Bước 4 | arXiv | arxiv.org/abs/2012.13681 |
| 48 | Li et al. 2023, *MetaDrive* | Tổng quát hoá theo kịch bản | Thư viện trường (có thể có bản arXiv) | doi.org/10.1109/TPAMI.2022.3190471 |
| 49 | Lin, Xie & Liu 2024, *… Traffic Flow Randomization* | Train hỗn hợp mật độ (E3b) | Open access (MDPI) | doi.org/10.3390/machines12040264 |
| 58 | Mahmud et al. 2017, *Application of proximal surrogate indicators for safety evaluation* | Tổng quan chỉ số an toàn thay thế | Open access hoặc thư viện trường | doi.org/10.1016/j.iatssr.2017.02.001 |
| 65 | Westhofen et al. 2022, *Criticality Metrics for Automated Driving* | Chọn chỉ số near-collision | Open access hoặc thư viện trường | doi.org/10.1007/s11831-022-09788-7 |

#### Không cần tải cho kế hoạch này

39 bài còn lại trong danh sách 66 bài không phục vụ trực tiếp câu hỏi nghiên cứu, gồm:
- các bài so DQN với PPO ở venue yếu hoặc chưa rõ môi trường (#11, #13, #14, #46);
- MARL (#08, #29, #54);
- LLM (#19, #41);
- safe RL nâng cao (#30, #32–#37);
- đối kháng (#52, #53);
- một số bài reward/lane change trùng nội dung.

Chỉ tải khi cần trích dẫn trong phần liên quan.

**Tổng:** P1 = 8, P2 = 10, P3 = 13 → **31 bài**. Trong đó có 4 bài mới chưa có trong danh sách 66 bài (#67–#70).

---

## 15. Cấu trúc thư mục code đề xuất

```
m2_rl_project/
├── ideas/
│   ├── research_plan_reward_vs_shield.md   ← tài liệu này
│   └── design_log.md                       ← nhật ký thiết kế (Mục 5.6)
├── papers/                                  ← PDF (download_papers.py)
├── src/
│   ├── envs/
│   │   ├── make_env.py        # tạo env với config + mật độ
│   │   ├── rewards.py         # wrapper reward Default/A/B/C + tham số quét
│   │   ├── shield.py          # shield TTC, trả về hành động + cờ can thiệp
│   │   └── ttc.py             # hàm tính TTC từ road.vehicles
│   ├── agents/
│   │   ├── ddqn.py
│   │   ├── ppo.py
│   │   └── baselines.py       # random, luật
│   ├── eval/
│   │   ├── evaluate.py        # module đánh giá dùng chung (Mục 6)
│   │   └── stats.py           # IQM, bootstrap CI, rliable
│   ├── train.py               # train một (thuật toán, reward, mật độ, seed)
│   └── record_video.py
├── configs/                   # YAML cho từng thí nghiệm E0–E5
├── scripts/
│   ├── run_E1.sh …            # chạy cả ma trận
│   └── make_figures.py        # sinh F1–F8, T1–T6 từ results/
├── results/                   # CSV/JSON thô, theo thí nghiệm/cấu hình/seed
├── figures/
├── videos/
├── tests/                     # unit test cho DDQN target, PPO ratio, TTC
├── requirements.txt
└── README.md                  # cách tái lập
```

Nguyên tắc:
- Mỗi run được xác định duy nhất bởi (thí nghiệm, thuật toán, reward, mật độ, seed).
- Kết quả lưu theo đường dẫn đó để `make_figures.py` tự gom lại.
- Không bao giờ sửa số liệu bằng tay.

---

## 16. Checklist nộp bài

**Code**
- [ ] DDQN: replay buffer, target network, mục tiêu Double DQN, ε-greedy
- [ ] PPO: actor-critic, GAE, clipped objective, entropy
- [ ] Qua kiểm tra CartPole, có unit test
- [ ] Xử lý đúng `terminated` và `truncated` khi tính target / GAE
- [ ] Reward A/B/C, shield TTC, module đánh giá
- [ ] `README.md` + `requirements.txt` đủ để tái lập
- [ ] Mỗi hình sinh lại được bằng một lệnh

**Thí nghiệm**
- [ ] Baseline random + luật
- [ ] DDQN và PPO cùng ngân sách bước, ≥ 5 seed
- [ ] Ít nhất 1 reward tuỳ chỉnh so với default (đã có A/B/C)
- [ ] Đánh giá 3 mật độ
- [ ] Độ nhạy siêu tham số
- [ ] Shield TTC

**Báo cáo**
- [ ] Câu hỏi nghiên cứu và giả thuyết nêu rõ ở đầu
- [ ] Phần lựa chọn thiết kế MDP có phương án thay thế và lý do
- [ ] Kết quả headline so với baseline (T0) ở đầu phần kết quả
- [ ] Kể lại 2–4 lần lặp thiết kế từ `design_log.md`
- [ ] Không dùng loss làm bằng chứng policy tốt
- [ ] Đủ 10 điểm so sánh của đề (Mục 4)
- [ ] Mọi hình có CI và ghi số seed
- [ ] Phân tích hành vi, không chỉ return
- [ ] Phân loại ca thất bại
- [ ] Thảo luận giới hạn của an toàn dựa trên reward
- [ ] Giới hạn và hướng mở rộng
- [ ] Trích dẫn đã kiểm tra

**Khác**
- [ ] Video ngắn: hành vi tốt + ca thất bại, DDQN và PPO
- [ ] Plot learning curve và chỉ số đánh giá
