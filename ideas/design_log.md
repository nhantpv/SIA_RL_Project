# Nhật ký thiết kế

Ghi **ngay lúc thay đổi**. Mỗi thay đổi về reward, observation, action, config môi trường hay siêu tham số mặc định là một dòng. Quy tắc ở Mục 5.6 của `research_plan_reward_vs_shield.md`.

- **Loại:** `reward` / `obs` / `action` / `env` / `hparam` / `metric` / `code-fix`
- **Bằng chứng:** hình, chỉ số, video hoặc run ID cho thấy vì sao cần đổi
- **Run trước / sau:** đường dẫn trong `results/` để so lại được
- **Đưa vào báo cáo?** đánh dấu những thay đổi có câu chuyện đáng kể (mục tiêu 2–4)

## Bảng nhật ký

| Mã | Ngày | Loại | Thay đổi gì | Bằng chứng / lý do | Run trước | Run sau | Kết quả sau thay đổi | Đưa vào báo cáo? |
|---|---|---|---|---|---|---|---|---|
| D0 | 04/12/2026 | env | Cấu hình khởi đầu: `highway-v0`, Kinematics 5×5 (`see_behind=False`), DiscreteMetaAction (tốc độ mục tiêu 20/25/30 m/s), duration=40 s, 1 quyết định/giây, 15 bước mô phỏng/giây, mật độ thấp/trung bình/cao = 0,5/1,0/1,5 với 30/50/70 xe, T\*=2,0 s | Mặc định của đề, xem Mục 5.5; `results/env_config.json`, `results/action_semantics.json` | — | — | Baseline: điền sau khi đo E0 | Không |
| D1 | 06/12/2026 | env | K1: mức thấp / trung bình / cao = mật độ 0,5 / 1,0 / 1,25 với 30 / 45 / 45 xe (D0: 0,5 / 1,0 / 1,5 với 30 / 50 / 70). Mức sàn (luôn SLOWER) 0% / 2% / 16% | 50 episode mỗi ô, seed `calib`. Ở 1,5 mức sàn là 42% và mọi baseline va chạm ≥ 42%; ở 2,0 là 100%. Không mức cao nào đạt mức sàn ≤ 5%, nên chọn 1,25: khoảng cách tới xe trước ngắn hơn mức trung bình 26% (quy tắc cần ≥ 25%). Cắt số xe không đổi kết quả của random và luật TTC trên 20 episode, tăng tốc mô phỏng ×1,19 ở 1,0 và ×2,1 ở 1,25; mức 0,5 không cắt được. `results/calib/measure/k1_density.csv`, `k1_trim.csv` | — | — | Báo cáo mức sàn 16% cạnh mọi kết quả ở mật độ cao; số xe được kiểm lại với agent đã train (plan 2, Task 5 và 9) | Có |
| D2 | 06/12/2026 | metric | K2: T\* = 2,0 s (giá trị KHNC, chưa đối chiếu Vogel 2003 và Minderhoud & Bovy 2001), ngưỡng phụ 1,5 và 3,0 s, T_khẩn 1,0 s, khoảng cách tối thiểu 10 m, biến thể S0. Shield và baseline luật TTC thêm kiểm khoảng cách thời gian (THW): chặn `FASTER` khi THW < 2,0 s, phanh khi THW < 1,0 s (commit 88693cc, spec 6.2) | Shield chỉ TTC: random va chạm 28 / 84 / 90% ở thấp / trung bình / cao (tắt shield 70 / 92 / 98%); T_khẩn = T\* = 3,0 s vẫn 8 / 42 / 82%. 40 trong 42 va chạm là đâm xe phía trước khi đi thẳng. Với THW, S0 và S1 cùng 32 episode va chạm trên 6 ô ở T\* 2,0 nên giữ S0. `k2_shield_ttc_only.csv`, `k2_headway_prototype.csv`, `k2_shield.csv` | — | — | Random có shield 0 / 0 / 16% (bằng mức sàn), tốc độ 23,9 / 22,0 / 21,3 m/s; luật TTC mới không shield 0 / 10 / 38% | Có |
| D3 | | | | | | | | |

## Ghi chú chi tiết

Chỉ viết cho những thay đổi đánh dấu "Đưa vào báo cáo". Viết theo dạng: **thấy gì → vì sao → sửa gì → kết quả**.

### D1 – Mức mật độ "cao" bị hạ từ 1,5 xuống 1,25

- **Thấy gì:** ở mật độ 1,5, ngay cả "luôn SLOWER" va chạm 42% số episode; random, luôn IDLE và luật TTC va chạm 100%.
- **Giả thuyết nguyên nhân:** `SLOWER` không xuống được dưới 20 m/s, trong khi dòng xe dày phía trước chậm hơn mức đó. 19 trong 21 ca va chạm của "luôn SLOWER" ở 1,5 là đâm xe phía trước, trải đều từ bước 2 tới bước 39, nên không phải do xe sinh ra quá sát lúc đầu.
- **Sửa gì:** mức cao là 1,25 với 45 xe (mức sàn 16%), và báo cáo mức sàn cạnh mọi kết quả ở mật độ cao.
- **Kết quả (kèm hình/bảng):** `results/calib/measure/k1_density.csv`.
- **Bài học:** ở môi trường này, mật độ cao đo khả năng thoát bằng đổi làn, vì giảm tốc thôi không đủ.

### D2 – Shield chỉ TTC gần như vô tác dụng; thêm kiểm khoảng cách thời gian

- **Thấy gì:** shield đúng mã giả KHNC để random va chạm 84% ở mật độ trung bình (92% khi tắt). Nâng T\* lên 3,0 s hay T_khẩn lên bằng T\* vẫn còn 42–84%. Luật TTC baseline va chạm 92% và shield không can thiệp lần nào.
- **Giả thuyết nguyên nhân:** TTC bằng vô cùng mỗi khi ego không tiến lại gần xe trước, dù chỉ cách vài mét, nên shield cho tăng tốc ở mọi khoảng cách; sau đó mỗi `SLOWER` chỉ hạ tốc độ mục tiêu 5 m/s một lần mỗi giây. Chuỗi hành động hay gặp nhất trước va chạm của luật TTC là `SLOWER > FASTER > SLOWER`.
- **Sửa gì:** thêm THW = gap ÷ tốc độ ego vào shield và luật TTC: chặn `FASTER` khi THW < 2,0 s, phanh khi THW < 1,0 s; không đè lên lần đổi làn đã qua kiểm tra.
- **Kết quả (kèm hình/bảng):** random có shield còn 0 / 0 / 16% va chạm (mức sàn 0 / 2 / 16%), đổi lại tốc độ trung bình ở mật độ trung bình giảm từ 25,2 xuống 22,0 m/s. `results/calib/measure/k2_shield.csv`.
- **Bài học:** một chỉ số an toàn đúng trong tài liệu (TTC) có thể vô dụng khi đặt lên một tập hành động thô; phải kiểm shield trên policy ngẫu nhiên trước khi dùng nó làm câu trả lời.

### D… – (tiêu đề ngắn)

- **Thấy gì:**
- **Giả thuyết nguyên nhân:**
- **Sửa gì:**
- **Kết quả (kèm hình/bảng):**
- **Bài học:**
