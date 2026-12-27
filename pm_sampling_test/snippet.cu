/*
 * CUPTI PM Sampling wrapper for matmult.cu (Pass-2 Hardware Profiler)
 */

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <sstream>
#include <stdio.h>
#include <string.h>
#include <thread>
#include <vector>

#ifdef _WIN32
#define strdup _strdup
#endif

// CUDA headers
#include <cuda.h>
#include <cuda_runtime.h>

#include "pm_sampling.h"

#ifndef N
#define N 100
#endif

#ifndef TILE
#define TILE 32
#endif

// ============================================================================
// GEMM Kernel (from matmult.cu)
// ============================================================================
__global__ void multMatrices(const float (*A)[N], const float (*B)[N], float (*C)[N])
{
    __shared__ float rowA[TILE][TILE];
    __shared__ float colB[TILE][TILE];

    int col = threadIdx.x + blockIdx.x * blockDim.x;
    int row = threadIdx.y + blockIdx.y * blockDim.y;

    float sum = 0.0f;

    for (int n = 0; n < (N + TILE - 1) / TILE; n++)
    {
        int tileCol = threadIdx.x + n * blockDim.x;
        int tileRow = threadIdx.y + n * blockDim.y;

        rowA[threadIdx.y][threadIdx.x] = (row < N && tileCol < N) ? A[row][tileCol] : 0.0f;
        colB[threadIdx.y][threadIdx.x] = (tileRow < N && col < N) ? B[tileRow][col] : 0.0f;

        __syncthreads();

        #pragma unroll
        for (int i = 0; i < TILE; i++)
        {
            sum += rowA[threadIdx.y][i] * colB[i][threadIdx.x];
        }

        __syncthreads();
    }

    if (row < N && col < N)
    {
        C[row][col] = sum;
    }
}

std::atomic<bool> stopDecodeThread(false);

// ============================================================================
// GEMM Workload Wrapper
// ============================================================================
class GemmWorkLoad
{
    float (*h_A)[N] = nullptr;
    float (*h_B)[N] = nullptr;
    float (*h_C)[N] = nullptr;

    float (*d_A)[N] = nullptr;
    float (*d_B)[N] = nullptr;
    float (*d_C)[N] = nullptr;

    size_t m_size = static_cast<size_t>(N) * N * sizeof(float);
    dim3 m_threadsPerBlock;
    dim3 m_numBlocks;

    cudaEvent_t m_start, m_stop;

public:
    GemmWorkLoad() :
        m_threadsPerBlock(TILE, TILE),
        m_numBlocks((N + TILE - 1) / TILE, (N + TILE - 1) / TILE)
    {}

    ~GemmWorkLoad() {}

    void SetUp()
    {
        h_A = new float[N][N];
        h_B = new float[N][N];
        h_C = new float[N][N]();

        srand(42); // Fixed seed for reproducibility across Pass 1 and Pass 2
        for (int i = 0; i < N; i++)
        {
            for (int j = 0; j < N; j++)
            {
                h_A[i][j] = 100.0f * ((float)rand() / (float)RAND_MAX);
                h_B[i][j] = 100.0f * ((float)rand() / (float)RAND_MAX);
            }
        }

        RUNTIME_API_CALL(cudaMalloc((void **)&d_A, m_size));
        RUNTIME_API_CALL(cudaMalloc((void **)&d_B, m_size));
        RUNTIME_API_CALL(cudaMalloc((void **)&d_C, m_size));

        RUNTIME_API_CALL(cudaMemcpy(d_A, h_A, m_size, cudaMemcpyHostToDevice));
        RUNTIME_API_CALL(cudaMemcpy(d_B, h_B, m_size, cudaMemcpyHostToDevice));

        RUNTIME_API_CALL(cudaEventCreate(&m_start));
        RUNTIME_API_CALL(cudaEventCreate(&m_stop));
    }

    cudaError_t LaunchKernel(bool recordEvents = true)
    {
        if (recordEvents) RUNTIME_API_CALL(cudaEventRecord(m_start));
        multMatrices<<<m_numBlocks, m_threadsPerBlock>>>(d_A, d_B, d_C);
        cudaError_t err = cudaGetLastError();
        if (recordEvents) RUNTIME_API_CALL(cudaEventRecord(m_stop));
        return err;
    }

    void PrintTiming()
    {
        RUNTIME_API_CALL(cudaEventSynchronize(m_stop));
        float ms = 0.0f;
        RUNTIME_API_CALL(cudaEventElapsedTime(&ms, m_start, m_stop));
        double gflops = ((2.0 * N * N * N) / ms) / 1e6;
        printf("\n[GEMM N=%d, TILE=%d] Elapsed time = %.6f ms, GFLOPS/s = %.2f\n",
               N, TILE, ms, gflops);
    }

    int Verify()
    {
        float allowed = 0.01f;
        for (int i = 0; i < N; i++)
        {
            for (int j = 0; j < N; j++)
            {
                float result = 0.0f;
                for (int k = 0; k < N; k++)
                {
                    result += h_A[i][k] * h_B[k][j];
                }
                float denom = (fabsf(result) > 1e-6f) ? fabsf(result) : 1.0f;
                float error = fabsf(result - h_C[i][j]) / denom;
                if (error > allowed)
                {
                    fprintf(stderr, "Error at (%d,%d): Expected %.2f, Actual %.2f, Error %.4f\n",
                            i, j, result, h_C[i][j], error);
                    return 1;
                }
            }
        }
        return 0;
    }

    void TearDown()
    {
        RUNTIME_API_CALL(cudaMemcpy(h_C, d_C, m_size, cudaMemcpyDeviceToHost));

        if (N <= 100)
        {
            if (Verify() == 0)
            {
                printf("Result verification passed.\n");
            }
            else
            {
                fprintf(stderr, "Error: Result verification failed.\n");
            }
        }

        RUNTIME_API_CALL(cudaEventDestroy(m_start));
        RUNTIME_API_CALL(cudaEventDestroy(m_stop));
        RUNTIME_API_CALL(cudaFree(d_A));
        RUNTIME_API_CALL(cudaFree(d_B));
        RUNTIME_API_CALL(cudaFree(d_C));

        delete[] h_A;
        delete[] h_B;
        delete[] h_C;
    }
};

// ============================================================================
// CUPTI PM Sampling Setup & Collection
// ============================================================================
struct ParsedArgs
{
    int deviceIndex = 0;
    int queryBaseMetrics = 0;
    int queryMetricProperties = 0;
    std::string chipName;
    uint64_t samplingInterval = 2000;              // 2us (override with -i)
    size_t hardwareBufferSize = 512 * 1024 * 1024; // 512MB
    uint64_t maxSamples = 10000;
    // Default known-good metrics; override with -m after checking ./pm_sampling -q
    std::vector<const char *> metrics =
    {
        "gr__cycles_active.avg",
        "gr__cycles_elapsed.max",
        "gpu__time_duration.sum",
        "sm__inst_executed_realtime.avg.per_cycle_active",
        "sm__cycles_active.avg"
    };
};

ParsedArgs parseArgs(int argc, char *argv[]);
void PmSamplingDeviceSupportStatus(CUdevice device);
int PmSamplingCollection(std::vector<uint8_t>& counterAvailibilityImage, ParsedArgs& args);
int PmSamplingQueryMetrics(std::string chipName, std::vector<uint8_t>& counterAvailibilityImage, ParsedArgs& args);
CUptiResult DrainSamplesOnce(
    std::vector<uint8_t>& counterDataImage,
    std::vector<const char *>& metricsList,
    CuptiPmSampling& cuptiPmSamplingTarget,
    CuptiProfilerHost& pmSamplingHost
);
void DecodeCounterData(
    std::vector<uint8_t>& counterDataImage,
    std::vector<const char *> metricsList,
    CuptiPmSampling& cuptiPmSamplingTarget,
    CuptiProfilerHost& pmSamplingHost,
    CUptiResult& result
);

int main(int argc, char *argv[])
{
    ParsedArgs args = parseArgs(argc, argv);
    DRIVER_API_CALL(cuInit(0));

    std::string chipName = args.chipName;
    std::vector<uint8_t> counterAvailibilityImage;

    if (args.deviceIndex >= 0)
    {
        CUdevice cuDevice;
        DRIVER_API_CALL(cuDeviceGet(&cuDevice, args.deviceIndex));
        PmSamplingDeviceSupportStatus(cuDevice);
        CuptiPmSampling::GetChipName(args.deviceIndex, chipName);
        CuptiPmSampling::GetCounterAvailabilityImage(args.deviceIndex, counterAvailibilityImage);
    }

    if (args.queryBaseMetrics || args.queryMetricProperties)
    {
        return PmSamplingQueryMetrics(chipName, counterAvailibilityImage, args);
    }
    else
    {
        return PmSamplingCollection(counterAvailibilityImage, args);
    }
}

int PmSamplingQueryMetrics(std::string chipName, std::vector<uint8_t>& counterAvailibilityImage, ParsedArgs& args)
{
    CuptiProfilerHost pmSamplingHost;
    pmSamplingHost.SetUp(chipName, counterAvailibilityImage);

    if (args.queryBaseMetrics)
    {
        std::vector<std::string> baseMetrics;
        CUPTI_API_CALL(pmSamplingHost.GetSupportedBaseMetrics(baseMetrics));
        printf("Base Metrics:\n");
        for (const auto& metric : baseMetrics)
        {
            printf("  %s\n", metric.c_str());
        }
        pmSamplingHost.TearDown();
        return 0;
    }

    if (args.queryMetricProperties)
    {
        for (const auto& metricName : args.metrics)
        {
            std::vector<std::string> subMetrics;
            CUPTI_API_CALL(pmSamplingHost.GetSubMetrics(metricName, subMetrics));
            printf("Sub Metrics for %s:\n", metricName);
            for (const auto& metric : subMetrics)
            {
                printf("  %s\n", metric.c_str());
            }
            std::string metricDescription;
            CUpti_MetricType metricType;
            CUPTI_API_CALL(pmSamplingHost.GetMetricProperties(metricName, metricType, metricDescription));
            printf("Metric Description: %s\n", metricDescription.c_str());
            printf("Metric Type: %s\n\n",
                   metricType == CUPTI_METRIC_TYPE_COUNTER ? "Counter" :
                   (metricType == CUPTI_METRIC_TYPE_RATIO) ? "Ratio" : "Throughput");
        }
        pmSamplingHost.TearDown();
        return 0;
    }

    pmSamplingHost.TearDown();
    return 0;
}

int PmSamplingCollection(std::vector<uint8_t>& counterAvailibilityImage, ParsedArgs& args)
{
    std::string chipName;
    CuptiPmSampling::GetChipName(args.deviceIndex, chipName);

    CuptiProfilerHost pmSamplingHost;
    pmSamplingHost.SetUp(chipName, counterAvailibilityImage);

    std::vector<uint8_t> configImage;
    CUPTI_API_CALL(pmSamplingHost.CreateConfigImage(args.metrics, configImage));

    CuptiPmSampling cuptiPmSamplingTarget;
    cuptiPmSamplingTarget.SetUp(args.deviceIndex);

    // 1. Enable PM sampling and configure interval
    CUPTI_API_CALL(cuptiPmSamplingTarget.EnablePmSampling(args.deviceIndex));
    CUPTI_API_CALL(cuptiPmSamplingTarget.SetConfig(configImage, args.hardwareBufferSize, args.samplingInterval));

    // 2. Create counter data image
    std::vector<uint8_t> counterDataImage;
    CUPTI_API_CALL(cuptiPmSamplingTarget.CreateCounterDataImage(args.maxSamples, args.metrics, counterDataImage));

    // 3. Set up GEMM workload & run 1 warmup launch before sampling
    GemmWorkLoad gemmWorkLoad;
    gemmWorkLoad.SetUp();
    RUNTIME_API_CALL(gemmWorkLoad.LaunchKernel(false));
    RUNTIME_API_CALL(cudaDeviceSynchronize());

    // 4. Launch the decode thread
    stopDecodeThread = false;
    CUptiResult threadFuncResult = CUPTI_SUCCESS;
    std::thread decodeThread(
        DecodeCounterData,
        std::ref(counterDataImage),
        std::ref(args.metrics),
        std::ref(cuptiPmSamplingTarget),
        std::ref(pmSamplingHost),
        std::ref(threadFuncResult)
    );

    auto joinDecodeThread = [&]() {
        stopDecodeThread = true;
        if (decodeThread.joinable())
        {
            decodeThread.join();
        }
        if (threadFuncResult != CUPTI_SUCCESS)
        {
            const char *errstr;
            cuptiGetResultString(threadFuncResult, &errstr);
            std::cerr << "DecodeCounterData Thread failed with error " << errstr << std::endl;
            return 1;
        }
        return 0;
    };

    // 5. Start PM sampling and launch GEMM once
    CUPTI_API_CALL(cuptiPmSamplingTarget.StartPmSampling());

    cudaError_t launchErr = gemmWorkLoad.LaunchKernel(true);
    if (launchErr != cudaSuccess)
    {
        std::cerr << "Kernel launch failed: " << cudaGetErrorString(launchErr) << std::endl;
        cuptiPmSamplingTarget.StopPmSampling();
        return joinDecodeThread();
    }

    cudaError_t syncErr = cudaDeviceSynchronize();
    if (syncErr != cudaSuccess)
    {
        std::cerr << "DeviceSync Failed: " << cudaGetErrorString(syncErr) << std::endl;
        cuptiPmSamplingTarget.StopPmSampling();
        return joinDecodeThread();
    }

    // 6. Stop PM sampling, join decode thread, and drain any remaining samples
    CUPTI_API_CALL(cuptiPmSamplingTarget.StopPmSampling());
    joinDecodeThread();
    CUPTI_API_CALL(DrainSamplesOnce(counterDataImage, args.metrics, cuptiPmSamplingTarget, pmSamplingHost));

    // 7. Print collected samples and GEMM timing
    pmSamplingHost.PrintSampleRanges();
    gemmWorkLoad.PrintTiming();

    // 8. Disable PM sampling and clean up
    CUPTI_API_CALL(cuptiPmSamplingTarget.DisablePmSampling());
    cuptiPmSamplingTarget.TearDown();
    pmSamplingHost.TearDown();
    gemmWorkLoad.TearDown();

    return 0;
}

CUptiResult DrainSamplesOnce(
    std::vector<uint8_t>& counterDataImage,
    std::vector<const char *>& metricsList,
    CuptiPmSampling& cuptiPmSamplingTarget,
    CuptiProfilerHost& pmSamplingHost)
{
    CUptiResult result = cuptiPmSamplingTarget.DecodePmSamplingData(counterDataImage);
    if (result != CUPTI_SUCCESS) return result;

    CUpti_PmSampling_GetCounterDataInfo_Params counterDataInfo {CUpti_PmSampling_GetCounterDataInfo_Params_STRUCT_SIZE};
    counterDataInfo.pCounterDataImage = counterDataImage.data();
    counterDataInfo.counterDataImageSize = counterDataImage.size();
    result = cuptiPmSamplingGetCounterDataInfo(&counterDataInfo);
    if (result != CUPTI_SUCCESS) return result;

    for (size_t sampleIndex = 0; sampleIndex < counterDataInfo.numCompletedSamples; ++sampleIndex)
    {
        pmSamplingHost.EvaluateCounterData(
            cuptiPmSamplingTarget.GetPmSamplerObject(),
            sampleIndex,
            metricsList,
            counterDataImage
        );
    }

    return cuptiPmSamplingTarget.ResetCounterDataImage(counterDataImage);
}

void DecodeCounterData(
    std::vector<uint8_t>& counterDataImage,
    std::vector<const char *> metricsList,
    CuptiPmSampling& cuptiPmSamplingTarget,
    CuptiProfilerHost& pmSamplingHost,
    CUptiResult& result)
{
    while (!stopDecodeThread)
    {
        result = DrainSamplesOnce(counterDataImage, metricsList, cuptiPmSamplingTarget, pmSamplingHost);
        if (result != CUPTI_SUCCESS)
        {
            const char *errstr;
            cuptiGetResultString(result, &errstr);
            std::cerr << "DecodeCounterData failed with error " << errstr << std::endl;
            return;
        }
    }
}

void PrintHelp()
{
    printf("Usage:\n");
    printf("  Query Metrics:\n");
    printf("    List Base Metrics : ./pm_sampling -d <deviceIndex> -q\n");
    printf("    List Submetrics   : ./pm_sampling -d <deviceIndex> -m <m1,m2,...> -p\n");
    printf("  PM Sampling:\n");
    printf("    Collection        : ./pm_sampling -d <deviceIndex> -i <interval> -s <maxSamples> -b <hwBufSize> -m <m1,m2,...>\n");
}

ParsedArgs parseArgs(int argc, char *argv[])
{
    ParsedArgs args;
    for (int i = 1; i < argc; i++)
    {
        std::string arg = argv[i];
        if (arg == "--device" || arg == "-d")                  args.deviceIndex = std::stoi(argv[++i]);
        else if (arg == "--samplingInterval" || arg == "-i")   args.samplingInterval = std::stoull(argv[++i]);
        else if (arg == "--maxsamples" || arg == "-s")         args.maxSamples = std::stoull(argv[++i]);
        else if (arg == "--hardwareBufferSize" || arg == "-b") args.hardwareBufferSize = std::stoull(argv[++i]);
        else if (arg == "--chip" || arg == "-c")               args.chipName = std::string(argv[++i]);
        else if (arg == "--queryBaseMetrics" || arg == "-q")   args.queryBaseMetrics = 1;
        else if (arg == "--queryMetricsProp" || arg == "-p")   args.queryMetricProperties = 1;
        else if (arg == "--metrics" || arg == "-m")
        {
            std::stringstream ss(argv[++i]);
            std::string metric;
            args.metrics.clear();
            while (std::getline(ss, metric, ','))
            {
                args.metrics.push_back(strdup(metric.c_str()));
            }
        }
        else if (arg == "--help" || arg == "-h")
        {
            PrintHelp();
            exit(EXIT_SUCCESS);
        }
        else
        {
            fprintf(stderr, "Invalid argument: %s\n", arg.c_str());
            PrintHelp();
            exit(EXIT_FAILURE);
        }
    }
    return args;
}

void PmSamplingDeviceSupportStatus(CUdevice device)
{
    CUpti_Profiler_DeviceSupported_Params params = { CUpti_Profiler_DeviceSupported_Params_STRUCT_SIZE };
    params.cuDevice = device;
    params.api = CUPTI_PROFILER_PM_SAMPLING;
    CUPTI_API_CALL(cuptiProfilerDeviceSupported(&params));

    if (params.isSupported != CUPTI_PROFILER_CONFIGURATION_SUPPORTED)
    {
        std::cerr << "Unable to profile on device " << device << std::endl;
        exit(EXIT_WAIVED);
    }
}
