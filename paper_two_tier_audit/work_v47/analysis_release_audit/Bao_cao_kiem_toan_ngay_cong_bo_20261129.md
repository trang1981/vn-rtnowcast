# Kiểm toán tập thông tin theo thời điểm công bố: Việt Nam và Mỹ

**Ngày thực hiện:** 29/11/2026. **Phạm vi:** tái tạo dự báo và đo tác động của nguồn tin lên mô hình Elastic Net chỉ dùng chỉ báo chính thức; kiểm tra mốc GDP và dự báo neo TimesFM 2.5. Đây là phân tích kiểm toán cho bản thảo V4.5, chưa phải bằng chứng rằng FAB-Gate-CP tốt hơn đối chứng.

## Quy trình tính toán

Với mỗi dự báo tại thời điểm $t$, hệ thống dựng $I(t)$ từ các giá trị có ngày công bố không muộn hơn $t$. Mỗi giá trị được gắn tháng tham chiếu, giá trị công bố lần đầu, ngày báo cáo, trạng thái trích xuất và đường dẫn nguồn. GDP của quý cần dự báo phải chưa công bố; nhãn GDP dùng để huấn luyện phải đã công bố. Những tháng chưa có dữ liệu giữ quy tắc điền tiến của mô hình gốc. Một giá trị đến sau $t$ được ghi là **bị giữ lại**, không được đưa vào dự báo.

Mỗi sự kiện Việt Nam được phát lại ở hai thời điểm $t_e-1$ ngày và $t_e$, với **cùng mô hình đã huấn luyện, cùng chân trời dự báo và cùng lịch sử GDP**. Gọi $f$ là Elastic Net và $x^-,x^+$ là các đặc trưng trước/sau báo cáo: $\Delta_e=f(x^+)-f(x^-)$. Thay riêng từng đặc trưng $s$ cho $\Delta_{e,s}$; do bộ dự báo này cộng tính theo các đặc trưng sau tiền xử lý, $\sum_s\Delta_{e,s}=\Delta_e$ đến sai số số học. Báo cáo cũng tính $\Delta SE=(f(x^+)-y)^2-(f(x^-)-y)^2$ và làm tương tự với đối chứng 50:50 khi giữ dự báo neo cố định. $\Delta SE<0$ nghĩa là sai số bình phương giảm trong cặp so sánh đó.

Phép kiểm Mỹ áp dụng cùng nguyên tắc lên hai phiên bản tháng liên tiếp của IP và CPI thuộc kho dữ liệu thời gian thực Philadelphia Fed. Vì tệp chỉ ghi **tháng phiên bản**, ngày cuối tháng là giới hạn công bố bảo thủ; không suy ra ngày phát hành chính xác của IP/CPI. Một phiên bản lai giữ nguyên những tháng đã biết và thêm quan sát mới, giúp tách phần *quan sát mới* với phần *sửa lại các tháng cũ* trong đặc trưng dự báo. Chân trời, mô hình, nhãn huấn luyện và GDP trễ đều được cố định trong phép so sánh.

## Kết quả đã chạy

| Phép kiểm | Việt Nam | Mỹ |
|---|---:|---:|
| Dự báo Elastic Net được tái tạo | 93, trong 31 quý (2019Q1–2026Q3) | 24, trong 24 quý (2019Q1–2024Q4) |
| Hàng huấn luyện lịch sử được kiểm tra | 138 hàng riêng biệt | 180 hàng được dựng từ phiên bản đương thời |
| Sai khác tối đa với dự báo Elastic Net lưu trước đó | $1.78\times10^{-15}$ | $8.88\times10^{-16}$ |
| Sự kiện đủ điều kiện đo trước/sau | 62 báo cáo NSO | 24 chuyển phiên bản tháng |
| Sự kiện làm dự báo thay đổi | 56 | 17 |
| Giảm / tăng sai số bình phương của Elastic Net | 39 / 17 | 9 / 8 |
| Trung bình $|\Delta_e|$ | 0,754 điểm phần trăm GDP tăng trưởng năm trên năm | 0,296 điểm phần trăm GDP tăng trưởng quý thường niên hóa |
| Sai khác tối đa giữa tổng tác động từng chỉ báo và tác động toàn sự kiện | $3.55\times10^{-15}$ | $8.88\times10^{-16}$ |
| Sử dụng giá trị có ngày/phiên bản muộn hơn thời điểm dự báo | 0 | 0 |

Ở Việt Nam, **530 quyết định tại ô đầu vào** thuộc 283 cặp chỉ báo–tháng có giá trị trong hồ sơ nhưng ngày công bố sau thời điểm dự báo tương ứng; quy trình đã giữ lại tất cả. Có 31 báo cáo tháng thứ ba trùng **ngày** công bố GDP quý, nên không thể xác định thứ tự trong ngày và đã loại khỏi phân tích sự kiện. Bộ 710 ô gốc có 540 ô trích xuất được và 170 ô chưa xác định; các ô chưa xác định được giữ khuyết rồi xử lý theo chính quy tắc điền tiến của mô hình.

Hai lần chạy lại riêng mô hình TimesFM 2.5 trên lịch sử GDP công bố lần đầu, cho Việt Nam và Mỹ, cho ra **cùng mã băm tệp kết quả** như bản đã lưu trước khi chạy. Trong gói mã, quy trình kiểm tra thêm rằng lịch sử GDP của dự báo neo không vượt ngày/phiên bản dự báo và 50:50 khớp bản lưu. Sai khác rất nhỏ của một vài số 50:50 Mỹ ($<10^{-7}$) là do làm tròn số thực trong tệp neo.

## Điều có thể học được

Trong mẫu Việt Nam, việc thêm một báo cáo thực sự có thể thay đổi mạnh dự báo chỉ báo: IIP làm thay đổi dự báo ở 52/62 sự kiện, bán lẻ ở 50/62; tổng độ lớn tuyệt đối của tác động bán lẻ là 33,03 điểm phần trăm qua các sự kiện, cao hơn IIP (15,65). Đây là **độ nhạy của mô hình đã ước lượng**, không phải tầm quan trọng nhân quả của các biến kinh tế. Ví dụ báo cáo 2021-07 làm dự báo 2021Q3 giảm 2,585 điểm phần trăm và sai số bình phương giảm 52,04 đơn vị; kết quả đơn lẻ này không thể ngoại suy thành quy tắc chuyển cổng.

Tại Mỹ, 17/24 thay đổi có độ lớn khác 0 nhưng chỉ 9 giảm sai số và 8 tăng sai số. Trung bình $\Delta SE$ âm chủ yếu chịu ảnh hưởng của giai đoạn 2020–2021; bỏ giai đoạn này, trung bình của 16 sự kiện còn lại chuyển sang **dương** ($+0,381$ đơn vị bình phương). Trong đặc trưng quý/hai tháng được dùng ở đây, phần thay đổi có ảnh hưởng đến dự báo đến từ quan sát tháng mới; sửa lại các tháng cũ có tác động bằng 0 lên chính đặc trưng này. Điều đó **không** nói rằng dữ liệu Mỹ không bị sửa lại ở các mục đích khác.

## Giới hạn và ý nghĩa đối với bài báo

- Sự kiện trong cùng quý phụ thuộc nhau; tỷ lệ 39/17 hay 9/8 và $\Delta SE$ là **mô tả ghép cặp**, không phải kiểm định nhân quả hoặc cam kết cải thiện ngoài mẫu. GDP Việt Nam năm trên năm và GDP Mỹ tăng trưởng quý thường niên hóa cũng không cùng thang đo để so trực tiếp độ lớn.
- 170/710 ô Việt Nam chưa trích xuất được; nhiều ô còn lại là trích xuất tự động, không phải toàn bộ đã được đối chiếu thủ công. Không thể kết luận *không có sai lệch thời gian nào trong toàn bộ dữ liệu gốc* chỉ từ 0 lần dùng muộn trong **sổ cái đã dựng**.
- Dữ liệu Mỹ cho biết tháng phiên bản, không cho biết thứ tự xuất bản trong ngày. Muốn tuyên bố *hai nước đều được kiểm toán theo ngày công bố thật*, cần thêm lịch phát hành và phiên bản chỉ báo Mỹ theo ngày.
- TimesFM 2.5 ra mắt sau phần lớn giai đoạn kiểm định. Tập đầu vào GDP là đúng lịch sử công bố, nhưng việc phát lại checkpoint là hồi cứu và không loại trừ dữ liệu tiền huấn luyện của checkpoint.
- Kết quả này làm rõ **đường đi từ công bố → tập thông tin → thay đổi dự báo → sai số** và tạo phép kiểm độc lập ở nước khác. Nó chưa chứng minh một bộ cổng dự báo mới vượt 50:50. Muốn lấy đây làm đóng góp phương pháp, cần so sánh rõ với một quy trình thiếu dấu thời gian, thử nghiệm chèn độ trễ/sai lịch có chủ đích và bổ sung bộ dữ liệu Mỹ có ngày công bố thực.

**Tệp kèm theo:** mã chạy một lệnh, băm đầu vào và mã, dấu vết ô dữ liệu, 93+24 dự báo tái tạo, 62+24 sự kiện và tác động theo từng chuỗi. Cột `delta_se_equal_mean` cho biết tác động khi giữ neo TimesFM cố định. Xem `README.md` để chạy lại và đọc định nghĩa từng đầu ra.
