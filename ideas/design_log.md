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
| D1 | | | | | | | | |
| D2 | | | | | | | | |

## Ghi chú chi tiết

Chỉ viết cho những thay đổi đánh dấu "Đưa vào báo cáo". Viết theo dạng: **thấy gì → vì sao → sửa gì → kết quả**.

### D… – (tiêu đề ngắn)

- **Thấy gì:**
- **Giả thuyết nguyên nhân:**
- **Sửa gì:**
- **Kết quả (kèm hình/bảng):**
- **Bài học:**
