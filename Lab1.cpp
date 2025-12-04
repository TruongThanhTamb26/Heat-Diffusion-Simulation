#include <iostream>
#include <omp.h>
#include <fstream>
#include <sstream>
#include <algorithm>

#define N 4000
#define N_kernel 3
#define pad 30

using namespace std;

constexpr int STRIDE = N + 2;
constexpr size_t TOTAL = static_cast<size_t>(STRIDE) * STRIDE;

inline size_t idx(int i, int j){
    return static_cast<size_t>(i) * STRIDE + j;
}

void apply_padding(float *matrix){
    for (int j = 0; j < STRIDE; ++j){
        matrix[idx(0, j)] = pad;
        matrix[idx(N + 1, j)] = pad;
    }
    for (int i = 0; i < STRIDE; ++i){
        matrix[idx(i, 0)] = pad;
        matrix[idx(i, N + 1)] = pad;
    }
}

// read file directly into padded coordinates
void read_file(float* matrix){
    fill(matrix, matrix + TOTAL, pad);

    ifstream file("heat_matrix.csv");
    if (!file.is_open()){
        cout << "file can not open" << endl;
        return;
    }

    string line;
    int i = 0;
    while (getline(file, line) && i < N) {
        stringstream ss(line);
        string value;
        int j = 0;
        while (getline(ss, value, ',') && j < N) {
            matrix[idx(i + 1, j + 1)] = stof(value);
            ++j;
        }
        ++i;
    }
    file.close();
    apply_padding(matrix);
}

float sequential(float *&matrix, float *&buffer, const float kernel[N_kernel][N_kernel], float *result, const int iterations){
    float *curr = matrix;
    float *next = buffer;

    apply_padding(curr);
    apply_padding(next);

    double start = omp_get_wtime();

    for (int iter = 0; iter < iterations; ++iter){
        for (int i = 1; i <= N; ++i){
            for (int j = 1; j <= N; ++j){
                float sum = 0.f;
                for (int di = 0; di < 3; ++di){
                    const int row = i + di - 1;
                    const size_t base = static_cast<size_t>(row) * STRIDE;
                    for (int dj = 0; dj < 3; ++dj){
                        const int col = j + dj - 1;
                        sum += curr[base + col] * kernel[di][dj];
                    }
                }
                next[idx(i, j)] = sum;
            }
        }
        swap(curr, next);
        apply_padding(next);
    }

    double elapsed = omp_get_wtime() - start;

    #pragma omp parallel for collapse(2)
    for (int i = 0; i < N; ++i){
        for (int j = 0; j < N; ++j){
            result[static_cast<size_t>(i) * N + j] = curr[idx(i + 1, j + 1)];
        }
    }

    matrix = curr;
    buffer = next;

    return static_cast<float>(elapsed);
}

float parallel1(float *&matrix, float *&buffer, const float kernel[N_kernel][N_kernel], float *result, const int iterations){
    float *curr = matrix;
    float *next = buffer;

    apply_padding(curr);
    apply_padding(next);

    double start = omp_get_wtime();

    for (int iter = 0; iter < iterations; ++iter){
        #pragma omp parallel for collapse(2)
        for (int i = 1; i <= N; ++i){
            for (int j = 1; j <= N; ++j){
                float sum = 0.f;
                for (int di = 0; di < 3; ++di){
                    const int row = i + di - 1;
                    const size_t base = static_cast<size_t>(row) * STRIDE;
                    for (int dj = 0; dj < 3; ++dj){
                        const int col = j + dj - 1;
                        sum += curr[base + col] * kernel[di][dj];
                    }
                }
                next[idx(i, j)] = sum;
            }
        }
        swap(curr, next);
        apply_padding(next);
    }

    double elapsed = omp_get_wtime() - start;

    #pragma omp parallel for collapse(2)
    for (int i = 0; i < N; ++i){
        for (int j = 0; j < N; ++j){
            result[static_cast<size_t>(i) * N + j] = curr[idx(i + 1, j + 1)];
        }
    }

    matrix = curr;
    buffer = next;

    return static_cast<float>(elapsed);
}

float parallel2(float *&matrix, float *&buffer, const float kernel[N_kernel][N_kernel], float *result, const int iterations){
    float *curr = matrix;
    float *next = buffer;

    apply_padding(curr);
    apply_padding(next);

    double start = omp_get_wtime();

    for (int iter = 0; iter < iterations; ++iter){
        #pragma omp parallel for schedule(dynamic, 64)
        for (int i = 1; i <= N; ++i){
            for (int j = 1; j <= N; ++j){
                float sum = 0.f;
                for (int di = 0; di < 3; ++di){
                    const int row = i + di - 1;
                    const size_t base = static_cast<size_t>(row) * STRIDE;
                    for (int dj = 0; dj < 3; ++dj){
                        const int col = j + dj - 1;
                        sum += curr[base + col] * kernel[di][dj];
                    }
                }
                next[idx(i, j)] = sum;
            }
        }
        swap(curr, next);
        apply_padding(next);
    }

    double elapsed = omp_get_wtime() - start;

    #pragma omp parallel for collapse(2)
    for (int i = 0; i < N; ++i){
        for (int j = 0; j < N; ++j){
            result[static_cast<size_t>(i) * N + j] = curr[idx(i + 1, j + 1)];
        }
    }

    matrix = curr;
    buffer = next;

    return static_cast<float>(elapsed);
}

int main(){
    static const float kernel[N_kernel][N_kernel] = {
        {0.05f, 0.1f, 0.05f},
        {0.1f,  0.4f, 0.1f},
        {0.05f, 0.1f, 0.05f}
    };

    const int iterations = 100;

    // Sequential
    {
        float *matrix = new float[TOTAL];
        float *buffer = new float[TOTAL];
        float *result = new float[static_cast<size_t>(N) * N];

        read_file(matrix);
        float time = sequential(matrix, buffer, kernel, result, iterations);
        cout << "Sequential: " << time << " seconds\n";

        delete[] matrix;
        delete[] buffer;
        delete[] result;
    }

    // Parallel 1
    {
        float *matrix = new float[TOTAL];
        float *buffer = new float[TOTAL];
        float *result = new float[static_cast<size_t>(N) * N];

        read_file(matrix);
        float time = parallel1(matrix, buffer, kernel, result, iterations);
        cout << "Parallel 1 (collapse): " << time << " seconds\n";

        delete[] matrix;
        delete[] buffer;
        delete[] result;
    }

    // Parallel 2
    {
        float *matrix = new float[TOTAL];
        float *buffer = new float[TOTAL];
        float *result = new float[static_cast<size_t>(N) * N];

        read_file(matrix);
        float time = parallel2(matrix, buffer, kernel, result, iterations);
        cout << "Parallel 2 (dynamic scheduling): " << time << " seconds\n";

        delete[] matrix;
        delete[] buffer;
        delete[] result;
    }

    return 0;
}