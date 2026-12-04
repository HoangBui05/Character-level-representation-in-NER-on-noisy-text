# BÁO CÁO CUỐI KỲ HỌC SÂU

## Vai trò của character-level representation trong Named Entity Recognition trên noisy text

## 1. Thông tin học phần và nhóm

| Thông tin | Nội dung |
|---|---|
| Tên môn học | Học sâu |
| Giảng viên hướng dẫn | Trần Quốc Hưng |
| Nhóm | 4 |
| Lớp | DHKL17A3HN |
| Tên đề tài | Vai trò của character-level representation trong Named Entity Recognition trên noisy text |

### Danh sách thành viên

| STT | Họ và tên | Mã sinh viên | Lớp |
|---:|---|---|---|
| 1 | Bùi Huy Hoàng | 23174600033 | DHKL17A3HN |
| 2 | Lê Anh Vũ | 23174600038 | DHKL17A3HN |
| 3 | Nguyễn Văn Tuấn Hưng | 23174600057 | DHKL17A3HN |
| 4 | Nguyễn Thị Phương Nhung | 23174600150 | DHKL17A3HN |

## 2. Câu hỏi và phạm vi nghiên cứu

Đồ án khảo sát câu hỏi: **Biểu diễn ở mức ký tự có giúp mô hình nhận diện thực thể chưa xuất hiện hoặc hiếm gặp tốt hơn trên văn bản nhiễu hay không?**

Thí nghiệm sử dụng WNUT 17 và ba mô hình PyTorch được huấn luyện từ đầu, không sử dụng pretrained model hoặc pretrained embedding:

1. **Baseline 1:** word embedding → BiLSTM → Softmax.
2. **Baseline 2 / ablation:** word embedding → BiLSTM → CRF.
3. **Mô hình đề xuất:** word embedding + character CNN → BiLSTM → CRF.

Notebook hiện tại bổ sung ablation có kiểm soát với cùng siêu tham số, đánh giá nhiều seed, paired bootstrap, thử độ bền với nhiễu ký tự tổng hợp và đánh giá bổ sung 3-fold cho entity hiếm. Random search riêng từng mô hình cũng được giữ lại như một thí nghiệm phụ, không dùng để thay thế phép so sánh có kiểm soát.

## 3. Dữ liệu

- Dataset được tải bằng `datasets.load_dataset("dany0407/wnut_17")`.
- WNUT 17 là dữ liệu nhận diện thực thể trên văn bản xã hội/noisy text. Dữ liệu đã token hóa; notebook giữ nguyên tokenization và chuỗi nhãn BIO của nguồn.
- Các loại entity gồm `corporation`, `creative-work`, `group`, `location`, `person` và `product`.

| Split | Số câu |
|---|---:|
| Train | 3.394 |
| Validation | 1.009 |
| Test | 1.287 |

Dataset cung cấp sẵn cả ba split. Validation được dùng để chọn checkpoint; test dành cho đánh giá cuối và không tham gia chọn siêu tham số.

Tần suất nhóm entity được tính từ surface form trong train sau khi chuẩn hóa chữ thường:

- **Unseen:** surface form chưa xuất hiện trong entity train.
- **Rare (1–2):** xuất hiện một hoặc hai lần trong entity train.
- **Frequent (3+):** xuất hiện ít nhất ba lần trong entity train.

Test có 1.079 gold entity: 1.055 unseen, 22 rare và 2 frequent. Nhóm rare/frequent có support nhỏ nên metric của các nhóm này cần được diễn giải thận trọng. “Unseen” chỉ nói surface form chưa gặp trong train, không có nghĩa mọi token trong span đều OOV.

EDA trong notebook ghi nhận word OOV theo token và character OOV theo ký tự:

| Split | Word OOV | Character OOV |
|---|---:|---:|
| Train | 0,00% | 0,00% |
| Validation | 16,70% | 0,32% |
| Test | 21,89% | 0,22% |

Test có khoảng một token trong năm không xuất hiện trong word vocabulary, trong khi tỷ lệ ký tự ngoài vocabulary thấp hơn nhiều. Đây là lý do hợp lý để thử character representation, nhưng riêng độ phủ ký tự không chứng minh rằng mô hình sẽ dự đoán đúng hơn.

## 4. Mô hình và tiền xử lý

- Word vocabulary và character vocabulary chỉ được xây từ train; embedding được khởi tạo ngẫu nhiên.
- Trong lúc train, từ được thay bằng `<UNK>` theo xác suất `α / (count + α)` để embedding OOV nhận được tín hiệu học.
- Character encoder dùng embedding ký tự, `Conv1d` với kernel size 3, ReLU và max-pooling trên các vị trí ký tự hợp lệ; vector character được ghép với word embedding trước BiLSTM.
- BiLSTM hai chiều tạo biểu diễn ngữ cảnh. Baseline 1 dự đoán nhãn độc lập bằng Softmax và cross-entropy; hai mô hình CRF dùng linear-chain CRF, có ràng buộc IOB2 khi tính likelihood và giải mã.
- Huấn luyện dùng Adam, gradient clipping 5,0, tối đa 30 epoch và early stopping theo validation entity-F1 với patience 8. Siêu tham số mặc định cho thí nghiệm có kiểm soát là learning rate 0,002; hidden size 128 mỗi hướng; dropout 0,5; word dimension 100; character dimension 30; 50 CNN filters; batch size 32; α = 1,0.

### 4.1. Sơ đồ kiến trúc

```mermaid
flowchart LR
    A["Câu đầu vào<br/>danh sách token"] --> B["Word Embedding<br/>100 chiều"]

    subgraph CRF_AB["Baseline 1: Softmax"]
        B --> C1["BiLSTM 2 chiều<br/>128 chiều mỗi hướng"]
        C1 --> D1["Linear layer"]
        D1 --> E1["Softmax"]
        E1 --> F1["Chuỗi nhãn BIO"]
    end

    subgraph CHAR["Nhánh ký tự"]
        A --> G["Character Embedding<br/>30 chiều"]
        G --> H["Conv1d<br/>kernel size 3"]
        H --> I["ReLU"]
        I --> J["Character max-pooling"]
    end

    subgraph CRF_CRF["Baseline 2: Word-BiLSTM-CRF"]
        B --> C2["BiLSTM 2 chiều<br/>128 chiều mỗi hướng"]
        C2 --> D2["Emission scores"]
        D2 --> E2["Linear-chain CRF"]
        E2 --> F2["Chuỗi nhãn BIO<br/>Viterbi decoding"]
    end

    subgraph PROPOSED["Mô hình đề xuất: Word+CharCNN-BiLSTM-CRF"]
        B --> K["Ghép word vector"]
        J --> K
        K --> L["BiLSTM 2 chiều<br/>128 chiều mỗi hướng"]
        L --> M["Emission scores"]
        M --> N["Linear-chain CRF"]
        N --> O["Chuỗi nhãn BIO<br/>Viterbi decoding"]
    end
```

- **Baseline 1:** Word Embedding → BiLSTM → Linear → Softmax.
- **Baseline 2 / ablation:** Word Embedding → BiLSTM → linear emissions → linear-chain CRF.
- **Mô hình đề xuất:** `(Word Embedding + Character CNN vector)` → BiLSTM → linear emissions → linear-chain CRF.

## 5. Thiết kế thực nghiệm

### 5.1. Ablation có kiểm soát và nhiều seed

Phép so sánh chính là **Word+CharCNN-BiLSTM-CRF** với **Word-BiLSTM-CRF**. Hai mô hình dùng cùng split, bộ siêu tham số mặc định, thứ tự shuffle, word-UNK mask và quy tắc early stopping; khác biệt kiến trúc chính là nhánh character. Chạy với ba seed **42, 123, 2024**. Baseline Softmax cũng được chạy để tham khảo, nhưng phép đo tác động của character tập trung vào cặp mô hình CRF.

### 5.2. Paired bootstrap

Trên dự đoán test của seed 42, notebook bootstrap theo câu 1.000 lần, lấy cùng các câu cho hai mô hình và tính `ΔF1 = F1(word+character) − F1(word-only CRF)`. Khoảng tin cậy 95% phản ánh biến thiên lấy mẫu test của seed này; nó không thay thế độ lệch giữa các seed. Phần tổng hợp nhiều seed được báo cáo riêng.

### 5.3. Thử độ bền với nhiễu tổng hợp

Notebook áp dụng các biến đổi ký tự gồm đổi hoa/thường, lặp ký tự, xóa, hoán đổi và thay ký tự tại các mức danh nghĩa 0%, 5%, 10%, 20% và 30%. Cùng dữ liệu nhiễu được đưa cho các mô hình; số token và nhãn BIO được giữ nguyên. Tỷ lệ token thực sự bị nhiễu lần lượt là 0%, 3,79%, 7,51%, 14,93% và 22,22%; tỷ lệ thực tế thấp hơn mức danh nghĩa vì không phải token nào cũng phù hợp để biến đổi. Đây là nhiễu nhân tạo bổ sung trên test, có thể vô tình làm đổi nghĩa và không đại diện hoàn toàn cho nhiễu tự nhiên.

### 5.4. Đánh giá bổ sung cho entity hiếm

Notebook thực hiện 3-fold trên train. Mỗi fold xây lại vocabulary và tần suất entity từ phần fit; dùng validation chính thức cho early stopping và fold holdout để đánh giá. Kết quả này là phân tích bổ sung, không gộp với test chính thức.

### 5.5. Random search phụ

Random search thử 8 cấu hình cho mỗi mô hình, tối đa 15 epoch mỗi lượt và patience 4; cấu hình được chọn theo validation entity-F1. Các mô hình được tune riêng nên kết quả phần này không phải ablation có kiểm soát, không dùng test để chọn siêu tham số.

## 6. Kết quả

### 6.1. F1 exact-span trên test — seed 42

Một entity chỉ được tính đúng khi khớp cả vị trí bắt đầu, vị trí kết thúc và loại entity.

| Mô hình | Nhóm | Support | Precision | Recall | F1 |
|---|---|---:|---:|---:|---:|
| Baseline 1: Word-BiLSTM-Softmax | Tất cả | 1.079 | 0,1382 | 0,0389 | 0,0607 |
| Baseline 1: Word-BiLSTM-Softmax | Unseen | 1.055 | 0,1309 | 0,0370 | 0,0576 |
| Baseline 1: Word-BiLSTM-Softmax | Rare (1–2) | 22 | 0,4000 | 0,0909 | 0,1481 |
| Baseline 1: Word-BiLSTM-Softmax | Frequent (3+) | 2 | 1,0000 | 0,5000 | 0,6667 |
| Baseline 2 / ablation: Word-BiLSTM-CRF | Tất cả | 1.079 | 0,1745 | 0,0380 | 0,0624 |
| Baseline 2 / ablation: Word-BiLSTM-CRF | Unseen | 1.055 | 0,1681 | 0,0370 | 0,0606 |
| Baseline 2 / ablation: Word-BiLSTM-CRF | Rare (1–2) | 22 | 0,5000 | 0,0455 | 0,0833 |
| Baseline 2 / ablation: Word-BiLSTM-CRF | Frequent (3+) | 2 | 1,0000 | 0,5000 | 0,6667 |
| Proposed: Word+CharCNN-BiLSTM-CRF | Tất cả | 1.079 | 0,2221 | 0,1381 | **0,1703** |
| Proposed: Word+CharCNN-BiLSTM-CRF | Unseen | 1.055 | 0,2226 | 0,1403 | **0,1721** |
| Proposed: Word+CharCNN-BiLSTM-CRF | Rare (1–2) | 22 | 0,1667 | 0,0455 | 0,0714 |
| Proposed: Word+CharCNN-BiLSTM-CRF | Frequent (3+) | 2 | 0,0000 | 0,0000 | 0,0000 |

Trên seed 42, mô hình đề xuất tăng F1 từ 0,0624 lên 0,1703 trên tất cả entity và từ 0,0606 lên 0,1721 trên unseen. Tuy vậy, recall trên unseen chỉ là 0,1403: mô hình vẫn bỏ sót phần lớn gold entity, nên mức cải thiện tương đối không đồng nghĩa hiệu năng tuyệt đối đã cao.

### 6.2. Chênh lệch F1: word+character so với word-only CRF

| Nhóm | F1 word+character | F1 word-only CRF | ΔF1 | Bootstrap 95% CI |
|---|---:|---:|---:|---:|
| Tất cả | 0,1703 | 0,0624 | +0,1079 | [0,0842; 0,1327] |
| Unseen | 0,1721 | 0,0606 | **+0,1115** | **[0,0883; 0,1366]** |
| Rare (1–2) | 0,0714 | 0,0833 | −0,0119 | [−0,2286; 0,1876] |
| Frequent (3+) | 0,0000 | 0,6667 | −0,6667 | [−1,0000; 0,0000] |

Bootstrap thực hiện 1.000 lần trên câu test của seed 42. CI không chứa 0 ở nhóm tất cả và unseen, ủng hộ mức tăng F1 trên split này; CI của rare chứa 0. Frequent chỉ có hai entity, vì vậy CI và F1 của nhóm này không đủ cơ sở để kết luận.

### 6.3. Kết quả trung bình qua ba seed

Bảng dưới đây báo cáo trung bình và độ lệch chuẩn của F1 giữa các seed trong thí nghiệm có kiểm soát.

| Mô hình | Nhóm | Support | Mean F1 ± Std |
|---|---|---:|---:|
| Baseline 1: Word-BiLSTM-Softmax | Tất cả | 1.079 | 0,0483 ± 0,0123 |
| Baseline 1: Word-BiLSTM-Softmax | Unseen | 1.055 | 0,0454 ± 0,0126 |
| Baseline 1: Word-BiLSTM-Softmax | Rare (1–2) | 22 | 0,1430 ± 0,0051 |
| Baseline 1: Word-BiLSTM-Softmax | Frequent (3+) | 2 | 0,4444 ± 0,3849 |
| Baseline 2: Word-BiLSTM-CRF | Tất cả | 1.079 | 0,0651 ± 0,0053 |
| Baseline 2: Word-BiLSTM-CRF | Unseen | 1.055 | 0,0625 ± 0,0038 |
| Baseline 2: Word-BiLSTM-CRF | Rare (1–2) | 22 | 0,1580 ± 0,0737 |
| Baseline 2: Word-BiLSTM-CRF | Frequent (3+) | 2 | 0,4444 ± 0,3849 |
| Proposed: Word+CharCNN-BiLSTM-CRF | Tất cả | 1.079 | **0,1642 ± 0,0088** |
| Proposed: Word+CharCNN-BiLSTM-CRF | Unseen | 1.055 | **0,1667 ± 0,0086** |
| Proposed: Word+CharCNN-BiLSTM-CRF | Rare (1–2) | 22 | 0,0238 ± 0,0412 |
| Proposed: Word+CharCNN-BiLSTM-CRF | Frequent (3+) | 2 | 0,0000 ± 0,0000 |

Chênh lệch F1 ghép cặp giữa mô hình có character và word-only CRF qua ba seed là **+0,0990 ± 0,0080** trên tất cả entity và **+0,1042 ± 0,0074** trên unseen. Với rare, chênh lệch trung bình là **−0,1342 ± 0,1117**; support test chỉ 22 và biến thiên lớn nên chưa thể kết luận chắc chắn. Frequent chỉ có hai entity; chạy nhiều seed không làm tăng support của test.

### 6.4. Độ bền trước nhiễu ký tự

Bảng dưới đây ghi mức suy giảm F1 tuyệt đối so với mức nhiễu 0% trên test, lấy trung bình qua ba seed.

| Mức nhiễu danh nghĩa | Token thực sự bị nhiễu | Word-BiLSTM-CRF: mean drop F1 | Word+CharCNN-BiLSTM-CRF: mean drop F1 |
|---:|---:|---:|---:|
| 5% | 3,79% | 0,0034 | 0,0042 |
| 10% | 7,51% | 0,0041 | 0,0125 |
| 20% | 14,93% | 0,0136 | 0,0277 |
| 30% | 22,22% | 0,0188 | 0,0379 |

Ở cả bốn mức nhiễu, mô hình đề xuất giảm F1 tuyệt đối nhiều hơn word-only CRF so với mức 0%. Vì F1 ban đầu của mô hình đề xuất cao hơn (0,1642 so với 0,0651), điều này không có nghĩa nó luôn cho F1 cuối thấp hơn; tuy nhiên, thí nghiệm này **không ủng hộ kết luận rằng character encoder giúp chống nhiễu ký tự tốt hơn**.

### 6.5. Kết quả tune riêng

Sau random search và huấn luyện lại bằng cấu hình tốt nhất theo validation, mô hình đề xuất đạt F1 test là **0,1701** trên toàn bộ, **0,1717** trên unseen và **0,0800** trên rare. Ba mô hình tune riêng cho kết quả:

| Mô hình tune riêng | Tất cả | Unseen | Rare | Frequent |
|---|---:|---:|---:|---:|
| Baseline 1: Word-BiLSTM-Softmax | 0,0607 | 0,0576 | 0,1481 | 0,6667 |
| Baseline 2: Word-BiLSTM-CRF | 0,0624 | 0,0606 | 0,0833 | 0,6667 |
| Proposed: Word+CharCNN-BiLSTM-CRF | **0,1701** | **0,1717** | 0,0800 | 0,0000 |

Kết quả tune riêng là một lần huấn luyện lại theo cấu hình được chọn bằng validation; đây không phải trung bình ba seed hay so sánh ablation có kiểm soát. Trên nhóm rare, F1 của mô hình đề xuất sau tuning thấp hơn word-only CRF.

### 6.6. Nhận xét

- Trong phép so sánh có kiểm soát, mô hình có character đạt mean F1 cao hơn word-only CRF trên tất cả test (0,1642 so với 0,0651) và nhóm unseen (0,1667 so với 0,0625) qua ba seed. Chênh lệch cùng chiều ở cả ba seed; bootstrap seed 42 cho CI không chứa 0 ở hai nhóm này. Đây là bằng chứng ủng hộ cải thiện trên split WNUT 17 này, không chứng minh khả năng tổng quát trên mọi nguồn dữ liệu.
- Mức F1 tuyệt đối của mô hình đề xuất vẫn còn thấp (0,1642 toàn bộ, recall trung bình 0,1282); mô hình bỏ sót nhiều entity dù cải thiện so với ablation. OOV word ở test là 21,89%, trong khi character OOV là 0,22%; kết quả phù hợp với khả năng tận dụng thông tin ký tự nhưng không chứng minh riêng cơ chế nào gây ra toàn bộ mức tăng.
- Kết quả rare không cho thấy lợi ích của character: mean F1 qua seed là 0,0238 so với 0,1580 của word-only CRF; chênh lệch ghép cặp trung bình −0,1342 ± 0,1117. Bootstrap seed 42 có CI [−0,2286; 0,1876], chứa 0. Trong 3-fold bổ sung trên train, F1 rare là 0,5510 với character và 0,5556 với word-only CRF (support 293), gần như tương đương và cũng không ủng hộ mức tăng. Đây không phải kết quả test chính thức và không loại bỏ bất định do split.
- Frequent chỉ có hai gold entity. Các F1 theo seed biến động mạnh; kết quả này không đủ để suy luận về hiệu quả với entity thường gặp.
- Trong thử nghiệm nhiễu tổng hợp, mô hình đề xuất giảm F1 tuyệt đối nhiều hơn word-only CRF ở mọi mức kiểm tra. Không có bằng chứng từ phép thử này rằng mô hình character bền hơn trước các biến đổi ký tự.
- Tuning riêng, thử nhiễu tổng hợp và 3-fold rare là các phân tích bổ sung có mục tiêu khác nhau; không gộp chúng với kết quả ablation chính.

### 6.7. Kết quả theo loại entity và mức OOV

F1 dưới đây là trung bình ± độ lệch chuẩn qua ba seed của mô hình đề xuất; support là số gold span trên test.

| Loại entity | Support | Mean F1 ± Std |
|---|---:|---:|
| corporation | 66 | 0,0000 ± 0,0000 |
| creative-work | 142 | 0,0557 ± 0,0275 |
| group | 165 | 0,0386 ± 0,0375 |
| location | 150 | 0,1595 ± 0,0084 |
| person | 429 | 0,2857 ± 0,0045 |
| product | 127 | 0,0193 ± 0,0168 |

Mô hình đạt kết quả tốt nhất trên `person` và `location`, nhưng F1 còn thấp trên các loại còn lại, đặc biệt `corporation` và `product`. Vì vậy, mức tăng F1 tổng thể không đồng nghĩa mô hình cải thiện đồng đều trên mọi loại entity.

Notebook cũng nhóm entity theo số token trong span không có trong word vocabulary: `none` (không có token OOV), `partial` (một phần token OOV) và `all` (mọi token OOV).

| Nhóm word OOV trong span | Support | Mean F1 ± Std |
|---|---:|---:|
| all | 727 | 0,1647 ± 0,0071 |
| none | 145 | 0,1639 ± 0,0508 |
| partial | 207 | 0,1620 ± 0,0108 |

F1 trung bình quan sát được khá gần nhau giữa ba nhóm OOV trong split này, nhưng độ lệch chuẩn ở nhóm `none` cao hơn (0,0508; support 145). Đây là mô tả theo nhóm, không phải phép đo nhân quả riêng cho character encoder.

### 6.8. Demo trên văn bản mới

Notebook chạy mô hình Final Tuned trên năm câu tự nhiên với các loại tên người, địa điểm, tổ chức, sản phẩm và tác phẩm; đầu ra gồm nhãn dự đoán theo token cùng cờ word/character OOV. Các câu demo không có nhãn gold nên chỉ minh họa hành vi dự đoán, **không phải phép đo accuracy/F1** và không thay thế kết quả trên test.

## 7. Phân tích lỗi và giới hạn

Notebook đối chiếu lỗi theo loại và mức độ overlap giữa span dự đoán với gold: thiếu entity, dự đoán thừa, sai ranh giới và sai loại. Một lỗi về ranh giới/loại có thể tạo đồng thời một FN và một FP. Không nên suy diễn nguyên nhân lỗi chính tả chỉ từ phân loại lỗi.

Các giới hạn chính:

- Kết quả chỉ dựa trên một split dataset; multi-seed đo biến thiên huấn luyện nhưng không đo biến thiên giữa các split.
- Rare/frequent có support test nhỏ; kết quả theo nhóm có độ bất định cao.
- Nhiễu tổng hợp chỉ mô phỏng một số phép biến đổi ký tự, không thay thế đánh giá trên các kiểu nhiễu tự nhiên.
- Random search có ngân sách giới hạn và được tune riêng; kết quả tuning không cô lập riêng tác động của character encoder.

## 8. Cài đặt và chạy notebook

### Yêu cầu

- Python và PyTorch tương thích với môi trường máy; CUDA được dùng tự động nếu khả dụng, nếu không notebook chạy CPU.
- Các thư viện gồm `datasets`, `numpy`, `pandas`, `matplotlib`, `scikit-learn` và `seqeval`.
- Kết nối Internet lần đầu để tải WNUT 17 từ Hugging Face.

### Cài thư viện

```bash
pip install -r requirements.txt
pip install scikit-learn seqeval
```

Notebook cũng có cell cài `datasets` và `seqeval` khi cần. Cài PyTorch theo hướng dẫn chính thức phù hợp với CPU/CUDA của máy.

### Chạy

1. Mở [`WNUT17_Character_NER.ipynb`](./WNUT17_Character_NER.ipynb) bằng Jupyter hoặc VS Code.
2. Chọn kernel Python có các thư viện cần thiết.
3. Chạy các cell từ trên xuống (`Run All`); notebook mặc định dùng `QUICK = False`, `RUN_TUNING = True` và ba seed.
4. Kết quả được lưu trong thư mục `wnut17_outputs/` tại thư mục làm việc.

Chạy đầy đủ có thể mất nhiều thời gian, đặc biệt trên CPU. Có thể đặt `QUICK = True` để kiểm tra kỹ thuật; chế độ này giảm số seed, epoch, mức nhiễu và số fold, đồng thời tắt tuning. **Không dùng kết quả QUICK để thay thế số liệu báo cáo.**

## 9. Tệp kết quả

Notebook lưu kết quả vào `wnut17_outputs/`, gồm:

- `wnut17_entity_metrics.csv`, `controlled_all_seeds.csv`, `controlled_summary.csv`: metrics trên test theo mô hình, nhóm entity và seed.
- `wnut17_ablation_bootstrap.csv`: chênh lệch F1 và bootstrap CI.
- `noise.csv`, `noise_summary.csv`, `noise_degradation.csv`: đánh giá nhiễu và mức suy giảm F1.
- `train_cv.csv`, `train_cv_summary.csv`: kết quả 3-fold bổ sung cho entity hiếm.
- `entity_type.csv`, `entity_type_summary.csv`, `entity_oov.csv`, `entity_oov_summary.csv`: kết quả theo loại entity và mức word OOV trong span.
- `wnut17_hyperparameter_search_v2.csv`, `tuned_results.csv`: random search và kết quả tune riêng.
- `errors.csv`, `paired_examples.csv`, `error_summary.csv`, `contrast_summary.csv`: phân tích lỗi và ví dụ đối chiếu.
- `eda.csv`, `parameters.csv`, `research_summary.csv`, các tệp PNG: thống kê dữ liệu, số tham số, tổng hợp kết quả và biểu đồ.

Các file CSV cùng tên ở thư mục gốc nếu có không nhất thiết là kết quả của phiên bản notebook hiện tại; dùng các file mới được tạo trong `wnut17_outputs/` để đối chiếu với quy trình trong README này.
