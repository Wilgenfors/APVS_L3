#define CL_TARGET_OPENCL_VERSION 210
#define CL_USE_DEPRECATED_OPENCL_1_2_APIS

#include <iostream>
#include <vector>
#include <fstream>
#include <sstream>
#include <chrono>
#include <iomanip>
#include <CL/cl.h>
#include <windows.h>.

#define CHECK(err, msg) \
    if ((err) != CL_SUCCESS) { \
        std::cerr << "OpenCL error " << (err) << " in: " << (msg) << std::endl; \
        return 1; \
    }

int main() {
    SetConsoleOutputCP(65001); // UTF-8 в консоли

    // Размеры массивов: от малого до экстремально большого
    const size_t sizes[] = { 10000, 1000000, 33554432, 100000000 };

    // ---------- 1. Платформа и устройство ----------
    cl_platform_id platform;
    CHECK(clGetPlatformIDs(1, &platform, nullptr), "clGetPlatformIDs");

    cl_device_id device;
    cl_int err = clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 1, &device, nullptr);
    if (err != CL_SUCCESS) {
        std::cout << "GPU не найдена, используется CPU-устройство." << std::endl;
        CHECK(clGetDeviceIDs(platform, CL_DEVICE_TYPE_CPU, 1, &device, nullptr), "clGetDeviceIDs (CPU)");
    }

    char devName[256];
    clGetDeviceInfo(device, CL_DEVICE_NAME, sizeof(devName), devName, nullptr);
    std::cout << "Устройство: " << devName << "\n" << std::endl;

    // ---------- 2. Контекст и очередь с профилированием ----------
    cl_context context = clCreateContext(nullptr, 1, &device, nullptr, nullptr, &err);
    CHECK(err, "clCreateContext");

    cl_command_queue queue = clCreateCommandQueue(context, device, CL_QUEUE_PROFILING_ENABLE, &err);
    CHECK(err, "clCreateCommandQueue");

    // ---------- 3. Загрузка и сборка ядра из kernel.cl ----------
    std::ifstream kfile("kernel.cl");
    if (!kfile.is_open()) {
        std::cerr << "Не найден файл kernel.cl рядом с exe-файлом" << std::endl;
        return 1;
    }
    std::stringstream kstream;
    kstream << kfile.rdbuf();
    std::string kernelSrc = kstream.str();
    const char* srcPtr = kernelSrc.c_str();
    size_t srcLen = kernelSrc.size();

    cl_program program = clCreateProgramWithSource(context, 1, &srcPtr, &srcLen, &err);
    CHECK(err, "clCreateProgramWithSource");

    err = clBuildProgram(program, 1, &device, nullptr, nullptr, nullptr);
    if (err != CL_SUCCESS) {
        size_t logSize = 0;
        clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, 0, nullptr, &logSize);
        std::vector<char> log(logSize + 1);
        clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, logSize, log.data(), nullptr);
        log[logSize] = '\0';
        std::cerr << "Ошибки сборки ядра:\n" << log.data() << std::endl;
        return 1;
    }

    cl_kernel kernel = clCreateKernel(program, "vector_add", &err);
    CHECK(err, "clCreateKernel");

    // 4. Таблица замеров 
    std::cout << "          N | CPU, мс | GPU полное, мс | GPU счет, мс | PCIe, мс\n";
    std::cout << "-----------------------------------------------------------------\n";

    for (size_t N : sizes) {
        std::vector<float> A(N, 1.0f), B(N, 2.0f), C(N, 0.0f);

        // CPU: последовательная версия -- НАШ МАССИВ
        auto cpuStart = std::chrono::high_resolution_clock::now();
        for (size_t i = 0; i < N; ++i) {
            C[i] = A[i] + B[i];
        }
        auto cpuEnd = std::chrono::high_resolution_clock::now();
        double cpuMs = std::chrono::duration<double, std::milli>(cpuEnd - cpuStart).count();

        // GPU: выделение буферов в видеопамяти
        cl_mem d_A = clCreateBuffer(context, CL_MEM_READ_ONLY, N * sizeof(float), nullptr, &err);
        if (err != CL_SUCCESS) {
            std::cerr << "N = " << N << ": не хватает памяти на устройстве, пропуск." << std::endl;
            continue;
        }
        cl_mem d_B = clCreateBuffer(context, CL_MEM_READ_ONLY, N * sizeof(float), nullptr, &err);
        cl_mem d_C = clCreateBuffer(context, CL_MEM_WRITE_ONLY, N * sizeof(float), nullptr, &err);

        // Пересылка Host -> Device (RAM -> VRAM)
        auto wrStart = std::chrono::high_resolution_clock::now();
        clEnqueueWriteBuffer(queue, d_A, CL_FALSE, 0, N * sizeof(float), A.data(), 0, nullptr, nullptr);
        clEnqueueWriteBuffer(queue, d_B, CL_FALSE, 0, N * sizeof(float), B.data(), 0, nullptr, nullptr);
        clFinish(queue);
        auto wrEnd = std::chrono::high_resolution_clock::now();
        double writeMs = std::chrono::duration<double, std::milli>(wrEnd - wrStart).count();

        // Установка аргументов и запуск ядра 
        clSetKernelArg(kernel, 0, sizeof(cl_mem), &d_A);
        clSetKernelArg(kernel, 1, sizeof(cl_mem), &d_B);
        clSetKernelArg(kernel, 2, sizeof(cl_mem), &d_C);
        int nInt = (int)N;
        clSetKernelArg(kernel, 3, sizeof(int), &nInt);

        size_t local = 256; // размер рабочей группы (Block Size)
        size_t global = ((N + local - 1) / local) * local; // округление вверх

        cl_event kev; // событие для профилирования времени ядра
        clEnqueueNDRangeKernel(queue, kernel, 1, nullptr, &global, &local, 0, nullptr, &kev);
        clFinish(queue);
        clWaitForEvents(1, &kev);

        // Чистое время счета ядра по профилированию OpenCL
        cl_ulong t0 = 0, t1 = 0;
        clGetEventProfilingInfo(kev, CL_PROFILING_COMMAND_START, sizeof(t0), &t0, nullptr);
        clGetEventProfilingInfo(kev, CL_PROFILING_COMMAND_END, sizeof(t1), &t1, nullptr);
        double kernelMs = (t1 - t0) * 1e-6; // наносекунды -> миллисекунды
        clReleaseEvent(kev);

        // Пересылка Device в Host (VRAM -> RAM) 
        auto rdStart = std::chrono::high_resolution_clock::now();
        clEnqueueReadBuffer(queue, d_C, CL_TRUE, 0, N * sizeof(float), C.data(), 0, nullptr, nullptr);
        auto rdEnd = std::chrono::high_resolution_clock::now();
        double readMs = std::chrono::duration<double, std::milli>(rdEnd - rdStart).count();

        double pcieMs = writeMs + readMs;   // пересылка туда + обратно
        double gpuTotalMs = pcieMs + kernelMs;

        // Выборочная проверка корректности: C[i] должно быть 3.0
        bool ok = (C[0] == 3.0f) && (C[N / 2] == 3.0f) && (C[N - 1] == 3.0f);

        std::cout << std::setw(11) << N << " | "
            << std::fixed << std::setprecision(3)
            << std::setw(7) << cpuMs << " | "
            << std::setw(14) << gpuTotalMs << " | "
            << std::setw(12) << kernelMs << " | "
            << std::setw(8) << pcieMs
            << (ok ? "" : "  <-- ОШИБКА ВЫЧИСЛЕНИЙ")
            << std::endl;

        clReleaseMemObject(d_A);
        clReleaseMemObject(d_B);
        clReleaseMemObject(d_C);
    }

    // ---------- 5. Освобождение ресурсов ----------
    clReleaseKernel(kernel);
    clReleaseProgram(program);
    clReleaseCommandQueue(queue);
    clReleaseContext(context);
    return 0;
}
