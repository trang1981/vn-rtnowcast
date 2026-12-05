# Hai phép kiểm bổ sung cho kiểm toán tập thông tin

**Ngày:** 29/11/2026. **Đối tượng:** bản thảo V4.5 về FAB-Gate-CP. Báo cáo này hoàn tất hai việc còn thiếu: đối chứng bỏ qua ngày công bố và phép kiểm Mỹ có ngày phát hành thực, tách biệt với phép kiểm Mỹ theo phiên bản tháng trước đó.

## Thiết kế

**Đối chứng bỏ qua ngày công bố.** Quy tắc sai cố ý coi giá trị của tháng $m$ là có sẵn ngay cuối tháng $m$. Phép so sánh chính giữ nguyên mô hình Elastic Net đã ước lượng và chỉ đổi đầu vào tại đúng ngày dự báo; phép nhạy cảm huấn luyện lại toàn bộ mô hình với quy tắc sai đó. Sổ cái ghi từng ô bị dùng trước ngày phát hành thực. Không dùng cách này để đề xuất vận hành: đây là **đối chứng rò rỉ thông tin**.

**Mỹ theo ngày.** Lấy thời điểm bắt đầu hiệu lực của từng giá trị trong ALFRED (`realtime_start_date`) cho chỉ số sản xuất công nghiệp INDPRO, CPI điều chỉnh mùa vụ CPIAUCSL và GDP thực GDPC1. Đối với mỗi lần công bố IP/CPI, dựng các đặc trưng từ trạng thái dữ liệu ngày trước và cuối ngày công bố. Mô hình được ước lượng lại trên các nhãn GDP đã ra mắt **trước sự kiện**, rồi giữ nguyên trong cặp so sánh. Tính riêng tác động IP và CPI lên dự báo; chỉ dùng lịch sử GDP được biết lúc đó. Chỉ có ngày, không có thứ tự trong ngày.

Tải ALFRED theo [định nghĩa giai đoạn hiệu lực thời gian thực](https://alfred.stlouisfed.org/help/downloaddata); đối soát ngày IP với [lịch G.17 của Cục Dự trữ Liên bang](https://www.federalreserve.gov/releases/G17/release_dates.htm) và ngày CPI với lịch năm của [BLS](https://www.bls.gov/schedule/2024/home.htm) (các năm 2018–2024). **144/144 ngày** của 2019–2024 trùng khớp. GDP công bố lần đầu tính từ ALFRED và chuỗi GDP đầu tiên của Philadelphia Fed khác nhau tối đa **0,00178 điểm phần trăm** trên 24 quý; vì vậy hai phép kiểm Mỹ được ghi nhãn nguồn riêng, không gộp RMSE của chúng.

Khác biệt thời điểm có ý nghĩa thực tế: GDP Mỹ 2019Q1 đã xuất hiện ngày **26/4/2019** trong ALFRED, trong khi cột đầu tiên có quý đó ở bộ phiên bản tháng Philadelphia Fed mang nhãn **2019-05**. Phép kiểm cũ vì thế bảo thủ theo tháng, nhưng không mô tả đúng ngày thông tin GDP bắt đầu tồn tại. Phép kiểm ALFRED sửa được đúng điểm này.

## Kết quả đối chứng sai thời điểm

| Chỉ tiêu | Việt Nam, GDP năm trên năm | Mỹ ALFRED, GDP quý thường niên hóa |
|---|---:|---:|
| Số dự báo kiểm tra | 93 (31 quý) | 24 (24 quý, mốc cuối tháng thứ hai) |
| Ô đầu vào bị dùng quá sớm bởi quy tắc sai | 234 lượt trên 26 dự báo; 115 cặp chuỗi–tháng riêng biệt | 48 lượt, hai chuỗi trên mỗi dự báo |
| Ô dữ liệu huấn luyện Việt Nam bị dùng quá sớm | 206 lượt riêng biệt | Huấn luyện sai ở nhánh refit trên cả các mốc lịch sử |
| RMSE đúng ngày | 2,8838 | 10,6232 |
| RMSE giả định sai, **cùng mô hình** | 2,8777 | 10,6403 |
| RMSE giả định sai, **huấn luyện lại** | 2,8767 | 9,9165 |
| Tỷ số RMSE sai/đúng, mô hình cố định; khoảng bootstrap 90% theo khối quý | 0,9979 [0,9871; 1,0035] | 1,0016 [0,9995; 1,0529] |
| Tỷ số RMSE sai/đúng, huấn luyện lại; khoảng bootstrap 90% | 0,9975 [0,9859; 1,0030] | 0,9335 [0,9020; 1,2356] |

Tại Việt Nam, các dự báo **trước 2024Q3** không khác ở hai cách dựng tập thông tin trong thiết kế này. Sau khi lịch báo cáo tháng chuyển sang tháng kế tiếp, 26/27 dự báo của 2024Q3–2026Q3 có ít nhất một đầu vào đến muộn. RMSE trên 27 dự báo này là **1,9109** nếu đúng ngày, **1,8789** nếu xem trước dữ liệu với cùng mô hình. Độ chênh đó là một ví dụ điểm số kiểm định có thể tưởng như đẹp hơn vì rò rỉ; khoảng bootstrap toàn mẫu vẫn chứa 1.

Ở Mỹ, huấn luyện lại trên dữ liệu nhìn trước khiến RMSE toàn mẫu giảm 10,6232 xuống 9,9165, nhưng khoảng bootstrap cũng chứa 1 và hiệu ứng chịu ảnh hưởng mạnh của khủng hoảng. **Loại 2020–2021**, RMSE đúng ngày là **2,0746**, còn nhánh huấn luyện sai là **2,4935**. Bởi vậy không được mô tả khác biệt toàn mẫu là cải thiện dự báo.

## Kết quả Mỹ ở cấp ngày công bố

Có **144 lần phát hành đầu tiên** của IP/CPI trong 24 quý 2019Q1–2024Q4, tất cả ở trước công bố GDP quý đích và không trùng ngày công bố GDP đầu tiên. Dự báo Elastic Net thay đổi ở **95** sự kiện: **57** lần giảm, **38** lần tăng sai số bình phương; 49 lần không đổi. Tác động theo IP và CPI cộng đúng bằng tác động cả ngày đến sai số máy tính. Trong 96 sự kiện ngoài 2020–2021, mức thay đổi sai số bình phương trung bình là **+0,0429**, tức không thấy quy luật rằng mỗi bản tin mới đều cải thiện dự báo.

Ví dụ mạnh nhất là bản tin IP **15/5/2020** trong quý 2020Q2: dự báo giảm 0,711 điểm phần trăm và sai số bình phương giảm 48,18. Đây là một sự kiện khủng hoảng chi phối số trung bình, không phải một quy tắc để tối ưu cổng dự báo. Một lần IP **17/3/2022** lại làm sai số bình phương tăng 7,69. Tất cả là thay đổi dự báo của **mô hình cố định trong từng cặp ngày**, không phải tác động nhân quả của thông tin vĩ mô.

## Ý nghĩa cho V4.5

Hai thí nghiệm bổ sung chứng minh quy trình có thể phát hiện dữ liệu đi trước ngày phát hành, phát lại lịch sử dự báo và phân rã tác động từng bản tin trên **hai nguồn dữ liệu độc lập với độ chính xác theo ngày**. Kết quả cũng nêu một rủi ro có thể kiểm tra: một backtest chứa thông tin tương lai đôi khi đạt RMSE thấp hơn; chỉ nhìn điểm số không phát hiện được rò rỉ.

Điều này **không** biến FAB-Gate-CP thành mô hình thắng 50:50. Nếu sửa bản thảo, đóng góp nên đặt ở giao thức kiểm toán và hiện tượng sai lệch do lịch công bố, đồng thời giữ kết quả phủ định của cổng. Phải mô tả phép kiểm Mỹ mới là **ALFRED theo ngày** và phép kiểm cũ là **Philadelphia Fed theo phiên bản tháng**; không thay số liệu của phép này bằng số liệu của phép kia. Các hạn chế còn lại: 170/710 ô Việt Nam chưa trích xuất, nhiều ô trích xuất tự động, không có thứ tự phát hành trong ngày, mẫu Mỹ chỉ 24 quý và TimesFM 2.5 là checkpoint phát hành sau giai đoạn kiểm định.

### Đoạn có thể đưa vào Methods và Results (tiếng Anh)

**Methods.** “We audit each nowcast against a source-level availability ledger. For a release dated $t_e$, we reconstruct the predictor vector at $t_e-1$ and at the end of $t_e$, fit the indicator model only on GDP labels available before the event, and hold its coefficients, horizon and lagged-GDP input fixed within the pair. The resulting forecast difference is decomposed by indicator. A deliberately invalid reference-month-end rule provides a timing-blind control, evaluated both with the original fitted model and after refitting under the same invalid rule. The US day-level validation uses ALFRED real-time periods for INDPRO, CPIAUCSL and GDPC1; the 144 indicator first-release dates agree with the agencies’ historical calendars.”

**Results.** “The timing-blind rule consumed 234 premature input slots across 26 of 93 Vietnam forecasts and injected 48 premature US observations across 24 second-month forecasts. Its apparent full-sample RMSE advantage was small in Vietnam (2.8777 versus 2.8838) and unstable in the United States: the blind-refit RMSE was 9.9165 versus 10.6232, but excluding 2020–2021 reversed the comparison (2.4935 versus 2.0746). In the independent US day-level replay, 95 of 144 IP/CPI publications changed the indicator forecast; 57 reduced and 38 increased paired squared error. These descriptive event effects do not establish a performance gain for disagreement gating.”

**Mã và dữ liệu dẫn xuất:** `collect_us_daily.py`, `complete_missing_checks.py`, sổ cái đối chiếu 144 ngày, dấu vết ngày hiệu lực, dự báo đúng/sai thời điểm, tác động 144 công bố và SHA-256 nguồn. Các tệp giá trị gốc Mỹ được tải trực tiếp từ cơ quan phát hành khi chạy lại, thay vì đóng gói phát tán.
