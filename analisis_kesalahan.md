# Analisis Kesalahan (Error Analysis)

Bagian ini membahas sumber-sumber kesalahan klasifikasi pada Eksperimen 3, dipisahkan
menjadi dua skenario: (1) saat jawaban model berupa teks bebas yang dipetakan ke label
melalui post-processing manual, dan (2) saat keluaran model dipaksa terstruktur melalui
Pydantic dan constrained decoding.

---

## 4.x.1 Kesalahan pada Post-processing Teks Bebas (Mode Manual)

Pada mode teks bebas, model menghasilkan jawaban tanpa batasan format dengan
`max_new_tokens = 15`, kemudian jawaban tersebut dipetakan ke salah satu dari empat label
menggunakan fungsi `normalize_answer()` yang bekerja dengan pencocokan kata kunci
(substring). Karena pemetaan ini bersifat heuristik, muncul beberapa sumber kesalahan.

**1. Ketergantungan pada heuristik pencocokan substring.** `normalize_answer()` menentukan
label berdasarkan kemunculan kata kunci tertentu, misalnya penanda penyebar
(`"penyebar"`, `"menyebar"`, `"sebar"`) untuk kelas `penyebar_konten_porno` dan penanda
penjaja (`"penjaja"`, `"prostitusi"`, `"pelacur"`, dll.) untuk kelas `penjaja_seks`.
Heuristik ini dapat salah tangkap apabila jawaban model memuat kata yang mirip tetapi
bermakna berbeda, atau sebaliknya meleset apabila jawaban model menggunakan sinonim yang
tidak terdaftar.

**2. Fallback ke kelas negatif.** Apabila tidak ada penanda yang cocok, fungsi
mengembalikan `non_porno` sebagai fallback. Konsekuensinya, jawaban model yang sebenarnya
mengindikasikan kelas lain tetapi tidak dikenali oleh heuristik akan dihitung sebagai
`non_porno`, sehingga menambah *false positive* pada kelas negatif. Sebaliknya, jawaban
yang sebenarnya `non_porno` tetapi memuat kata "porno" (misalnya negasi yang tidak
tertulis eksplisit) dapat salah masuk ke kelas lain.

**3. Urutan pemeriksaan menentukan hasil.** Pemeriksaan dilakukan berurutan: negasi,
kemudian penanda penyebar, kemudian penanda penjaja, kemudian kata "porno"/"percakapan"
sebagai penanda `percakapan_porno`. Karena beberapa label mengandung kata yang sama
(kata "porno" muncul pada tiga dari empat label), urutan ini menentukan label akhir.
Jawaban yang memuat lebih dari satu penanda akan dimenangkan oleh penanda yang diperiksa
lebih dahulu, sehingga kesalahan sistematis dapat terjadi pada kelas yang saling
tumpang tindih.

**4. Jawaban terpotong.** Dengan `max_new_tokens = 15`, jawaban model dapat terpotong di
tengah label yang panjang (misalnya `penyebar_konten_porno`). Heuristik tetap dapat
menebak dari awalan yang muncul, tetapi tebakan ini tidak selalu sesuai dengan maksud
model yang sebenarnya.

**5. Jawaban di luar format yang diharapkan.** Model dapat menghasilkan jawaban berupa
kalimat penjelasan, alasan, atau format lain yang tidak berupa label tunggal. Heuristik
berusaha "menyelamatkan" jawaban semacam ini dengan mencari kata kunci, tetapi proses
penyelamatan ini menambah ketidakpastian dan tidak menjamin kebenaran label.

Ringkasnya, kesalahan pada mode manual bersumber dari **proses pemetaan jawaban ke label**
yang heuristik dan tidak sempurna, bukan semata-mata dari keputusan model.

---

## 4.x.2 Kesalahan pada Output Terstruktur (Pydantic + Constrained Decoding)

Pada mode terstruktur, model dipaksa menghasilkan tepat salah satu dari empat keluaran
JSON yang valid melalui constrained decoding (trie token + `LogitsProcessor`). Seluruh
run memperoleh *format validity* 100% (2.044/2.044), yang berarti format keluaran selalu
valid. Namun, validitas format tidak menjamin kebenaran label, dan beberapa sumber
kesalahan tetap muncul.

**1. Validitas format tidak sama dengan kebenaran label.** Constrained decoding hanya
menjamin bahwa keluaran berbentuk salah satu dari empat JSON yang valid; ia tidak
menentukan label mana yang benar. Dengan demikian, *format validity* 100% tidak dapat
dibaca sebagai indikasi kualitas klasifikasi, melainkan hanya indikasi bahwa batasan
format berhasil diterapkan.

**2. Model dipaksa memilih label ketika tidak yakin.** Pada mode terstruktur model tidak
memiliki mekanisme "tidak tahu" atau penolakan. Ketika model ragu, greedy decoding tetap
memilih jalur token dengan skor tertinggi di antara empat keluaran yang diizinkan, yang
pada model yang bingung cenderung jatuh ke kelas tertentu. Fenomena ini terlihat paling
jelas pada Mistral-7B zero-shot: dari 1.394 teks `percakapan_porno`, sebanyak 951 teks
diprediksi sebagai `non_porno`, sehingga distribusi prediksi kolaps ke kelas negatif
(`non_porno` diprediksi 1.305 kali padahal jumlah sebenarnya 399). Akibatnya, Macro-F1
Mistral zero-shot pada mode terstruktur (0,391) bahkan sedikit lebih rendah daripada
teks bebas (0,405), dengan Δ sebesar −0,014 — satu-satunya penurunan di antara seluruh
run.

**3. Tidak ada kelas "penyangga" (bantalan).** Karena hanya empat label yang diizinkan
dan tidak ada opsi "bukan salah satu dari empat", model yang ragu dipaksa masuk ke salah
satu label. Hal ini memperburuk kelas minoritas sekaligus menurunkan F1 kelas `non_porno`
secara konsisten di seluruh model (F1 `non_porno` berkisar 0,33–0,54, terendah dibanding
kelas lain). Kelas `penjaja_seks` juga terdampak pada model tertentu, misalnya DeepSeek-7B
yang hanya mencapai F1 0,12–0,22 untuk kelas tersebut.

**4. Keputusan pada batas token.** Constrained decoding bekerja pada level token, sehingga
label dengan awalan token yang sama diputuskan pada token pembedanya. Sebagai contoh,
`penyebar_konten_porno` dan `penjaja_seks` dapat memiliki awalan token yang sama
(misalnya token `pen`). Keputusan akhir bergantung pada skor token pembeda, dan jika
skor pada titik tersebut rendah, label dapat tertukar.

**5. Hanya satu tokenisasi kanonik yang diizinkan.** Daftar keluaran valid ditokenisasi
dengan satu cara pemecahan token per label. Pemecahan token alternatif (yang mungkin
lebih alami bagi model pada konteks tertentu) tidak tersedia. Dalam praktik hal ini jarang
menimbulkan masalah karena format JSON yang sama juga ditulis pada instruksi prompt dan
contoh few-shot, tetapi tetap merupakan keterbatasan yang perlu dicatat.

**6. Pengaruh format JSON terhadap perilaku model.** Memaksa keluaran JSON dapat
mengubah distribusi keputusan model dibandingkan teks bebas. Pada sebagian besar run
perubahan ini positif (Δ Macro-F1 positif), tetapi pada kasus tertentu justru negatif
(Mistral zero-shot). Temuan ini sejalan dengan hasil penelitian lain yang menunjukkan
bahwa pembatasan format dapat memengaruhi performa model, sehingga dampak structured
output perlu dievaluasi per model dan per mode, bukan diasumsikan selalu menguntungkan.

---

## Perbandingan Ringkas

Secara ringkas, sumber kesalahan kedua mode berbeda: pada mode manual kesalahan banyak
berasal dari **heuristik pemetaan jawaban ke label**, sedangkan pada mode terstruktur
kesalahan berasal dari **keputusan model itu sendiri** yang dipaksa ke dalam format valid.
Mode terstruktur menghilangkan kesalahan format, tetapi menyingkap (dan pada kasus
tertentu memperbesar) kesalahan klasifikasi akibat ketidakpastian model — terutama
kecenderungan kolaps ke kelas negatif `non_porno`.
