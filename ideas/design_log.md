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
| D1 | 06/12/2026; sửa 10/12/2026 | env | K1: mức thấp / trung bình / cao = mật độ 0,5 / 1,0 / 1,25 với 30 / 45 / 70 xe (D0: 0,5 / 1,0 / 1,5 với 30 / 50 / 70). Điểm dừng 1 (06/12) chốt 45 xe ở mức cao; điểm dừng 2 (10/12) trả mức cao về số xe gốc 70. Mức sàn (luôn SLOWER) 0% / 2% / 16%, đo với 45 xe ở mức cao; mức sàn dùng cho kết luận được tính lúc phân tích, với số xe đã chốt | 50 episode mỗi ô, seed `calib`. Ở 1,5 mức sàn là 42% và mọi baseline va chạm ≥ 42%; ở 2,0 là 100%. Không mức cao nào đạt mức sàn ≤ 5%, nên chọn 1,25: khoảng cách tới xe trước ngắn hơn mức trung bình 26% (quy tắc cần ≥ 25%). Cắt số xe không đổi kết quả của random và luật TTC trên 20 episode, tăng tốc mô phỏng ×1,19 ở 1,0 và ×2,1 ở 1,25; mức 0,5 không cắt được. Kiểm lại bằng agent đã train (Task 5 Step 5): ở 1,0, 45 xe đạt; ở 1,25, 45 xe không đạt (ddqn·default: 1/20 episode đổi kết quả va chạm, 5/20 đổi độ dài, tốc độ lệch 0,92 m/s), 50, 55, 60 cũng không đạt, 65 đạt. Hai agent dùng để kiểm (ddqn·default, ddqn·C_scale) va chạm 90% và 65% ở mật độ cao, đi trung bình 734 m và 759 m, trong khi ddqn·B_scale đi 917 m: 65 chưa được kiểm với agent sống lâu, nên giữ 70. `results/calib/measure/k1_density.csv`, `k1_trim.csv`, `results/calib_long/eval/calib/` | — | — | Báo cáo mức sàn cạnh mọi kết quả ở mật độ cao | Có |
| D2 | 06/12/2026 | metric | K2: T\* = 2,0 s (giá trị KHNC, chưa đối chiếu Vogel 2003 và Minderhoud & Bovy 2001), ngưỡng phụ 1,5 và 3,0 s, T_khẩn 1,0 s, khoảng cách tối thiểu 10 m, biến thể S0. Shield và baseline luật TTC thêm kiểm khoảng cách thời gian (THW): chặn `FASTER` khi THW < 2,0 s, phanh khi THW < 1,0 s (commit 88693cc, spec 6.2) | Shield chỉ TTC: random va chạm 28 / 84 / 90% ở thấp / trung bình / cao (tắt shield 70 / 92 / 98%); T_khẩn = T\* = 3,0 s vẫn 8 / 42 / 82%. 40 trong 42 va chạm là đâm xe phía trước khi đi thẳng. Với THW, S0 và S1 cùng 32 episode va chạm trên 6 ô ở T\* 2,0 nên giữ S0. `k2_shield_ttc_only.csv`, `k2_headway_prototype.csv`, `k2_shield.csv` | — | — | Random có shield 0 / 0 / 16% (bằng mức sàn), tốc độ 23,9 / 22,0 / 21,3 m/s; luật TTC mới không shield 0 / 10 / 38% | Có |
| D3 | 10/12/2026 | hparam | K3: số bước T của quy mô `full` chưa chốt; T được chọn bằng pilot T (plan 2, mục "Sau điểm dừng 2") theo quy tắc ghi trước, trong 100 000 / 120 000 / 150 000 / 200 000. E2 5 seed (`main`), E5 3 seed, 50 episode đánh giá. Ma trận P0–P4: 146 run train mới và 2 run TIMING | Quy tắc "phẳng trong ±10%" (Task 5 Step 2) không đo được với DDQN: ở nửa sau `calib_long` (mốc 50 000 → 100 000), trung vị của độ thay đổi tương đối của `return_train` giữa hai mốc liên tiếp là 11–18% với bốn run DDQN không shield (default, B, C, C_scale; B_scale 21%). PPO đã gần phẳng ở 100 000: với ppo·B và ppo·C, độ lệch chuẩn chia trung bình là 2,7–3,6%; độ dốc từ −1,3% (ppo·default) đến +1,3% (ppo·C) mỗi 10 000 bước. Vì vậy chọn T bằng phép đo trực tiếp | `results/calib_long/runs/` | — | | Có |
| D4 | 10/12/2026 | hparam | K5, Task 7: ba ứng viên mỗi thuật toán, ghi trước khi train (`configs/algos.yaml`, biến thể `cand1`–`cand3`; thí nghiệm `CAL2` ở `calib_long`: reward `default`, seed 0, mật độ trung bình, 100 000 bước). DDQN: `cand1` = `lr` 2,5e-4 và `target_update` 2000 (ổn định); `cand2` = `updates_per_step` 4 (hiệu quả mẫu); `cand3` = `lr` 2,5e-4, `target_update` 1000, `updates_per_step` 2 (cả hai, mức vừa). PPO: `cand1` = `n_steps` 128 (cập nhật policy thường gấp 4, số bước gradient trên mỗi mẫu giữ nguyên); `cand2` = `n_steps` 128 và `ent_coef` 0,001; `cand3` = `n_steps` 256 và `lr` 6e-4. Không giá trị nào trùng lưới E5 | Ở `calib_long`, return của greedy policy DDQN mặc định nhảy 11–18% giữa hai mốc (D3); PPO mặc định có `explained_variance` 0,07 ở mốc cuối và chỉ hơn `random` 0,002 điểm `rps_default` (điểm dừng 2). Tiêu chí ghi trước: trung bình `return_train` trên các mốc đường học có `step` > 2/3 `total_steps` (70 000 → 100 000, 7 mốc × 10 seed `curve`). Mặc định: DDQN 24,82, PPO 27,77. Chỉ đổi mặc định khi ứng viên hơn mặc định trên 15%, tức DDQN > 28,54, PPO > 31,93; nhiều ứng viên vượt thì chọn ứng viên có trung bình cao nhất. Không chọn theo tỉ lệ va chạm | `results/calib_long/runs/ddqn__default__medium__none__default__kinematics__s0`, `ppo__default__…__s0` | `results/calib_long/runs/<algo>__default__medium__none__cand<k>__kinematics__s0` |  Tiêu chí (70 000–100 000): DDQN mặc định 24,82; `cand1` 28,14 (+13,4%); `cand2` 32,91 (+32,6%, duy nhất vượt 28,54; cả 7 mốc 31–38 đều trên mốc cao nhất của mặc định 28,7); `cand3` 27,59 (+11,1%). PPO mặc định 27,77; `cand1` 27,59 (−0,6%); `cand2` 24,64 (−11,3%); `cand3` 27,54 (−0,8%); không ứng viên nào vượt 31,93. Theo quy tắc: DDQN → `cand2`, PPO giữ mặc định. Tham khảo, không dùng để chọn (seed `calib`, 20 episode mỗi mật độ, không shield): va chạm ở trung bình / cao: DDQN mặc định 35% / 90%, `cand2` 20% / 40%, tốc độ 29,3 / 29,0 m/s; PPO mặc định 30% / 60%. Train `cand2` chậm hơn `cand1` khoảng 2% trong cùng đợt (1,68 so với 1,72 bước/giây). 1 seed train. Chốt: chờ người dùng (Task 7 Step 4) | |
| D5 | | | | | | | | |

## Ghi chú chi tiết

Chỉ viết cho những thay đổi đánh dấu "Đưa vào báo cáo". Viết theo dạng: **thấy gì → vì sao → sửa gì → kết quả**.

### D1 – Mức mật độ "cao" bị hạ từ 1,5 xuống 1,25

- **Thấy gì:** ở mật độ 1,5, ngay cả "luôn SLOWER" va chạm 42% số episode; random, luôn IDLE và luật TTC va chạm 100%.
- **Giả thuyết nguyên nhân:** `SLOWER` không xuống được dưới 20 m/s, trong khi dòng xe dày phía trước chậm hơn mức đó. 19 trong 21 ca va chạm của "luôn SLOWER" ở 1,5 là đâm xe phía trước, trải đều từ bước 2 tới bước 39, nên không phải do xe sinh ra quá sát lúc đầu.
- **Sửa gì:** mức cao là mật độ 1,25 (mức sàn 16%), và báo cáo mức sàn cạnh mọi kết quả ở mật độ cao. Điểm dừng 1 cắt số xe ở mức cao xuống 45; điểm dừng 2 trả về 70, vì phép kiểm cắt xe bằng agent đã train không đạt ở 45 và 65 chỉ được kiểm với hai agent va chạm sớm.
- **Kết quả (kèm hình/bảng):** `results/calib/measure/k1_density.csv`, `k1_trim.csv`.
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

## Giới hạn và ghi chú cho báo cáo

Những điểm không phải thay đổi thiết kế nhưng báo cáo phải nêu.

- **SLOWER không xuống được dưới 20 m/s** (K6, 10/12/2026). Ở mật độ cao không shield nào phanh kịp: ở `calib_long`, baseline luôn SLOWER va chạm 3/20 episode ở mật độ cao (45 xe), cả ba là đâm xe phía trước (`results/calib_long/failures.csv`).
- **Hai bộ seed cho hai mức va chạm khác nhau** (10/12/2026). Trên cùng một mô hình (mốc cuối của 14 run `calib_long`), 10 seed của đánh giá định kỳ cho tỉ lệ va chạm cao hơn bộ seed `calib` (trung bình 29% so với 19%, Wilcoxon p = 0,015). Đường học F1 chỉ dùng để xem xu hướng, không so mức với bảng cuối.
- **Khoảng tin cậy với 5 seed** (K7, 10/12/2026). Với 5 seed, khoảng bootstrap 95% thực tế chỉ phủ khoảng 85%.
