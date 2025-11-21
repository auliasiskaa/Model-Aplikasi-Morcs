import requests

url = "http://192.168.43.119:5000/prediksi-keluhan"
data = {
    "deskripsi": "fitur display antrian poli menggunakan layar TV di ruang tunggu poli"
}

# Mengirim data ke API dengan metode POST
response = requests.post(url, json=data)

# Menampilkan status HTTP (misalnya 200 jika sukses)
print("Status Code:", response.status_code)

# Menampilkan hasil prediksi dalam format JSON
print("Response JSON:", response.json())
