/*
 * CUPTI PM Sampling wrapper for matmult.cu (Pass-2 Hardware Profiler)
 * Exports trimmed active samples to CSV with one column per -m metric.
 */

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdio.h>
#include <string.h>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#define strdup _strdup
#endif

// CUDA headers
#include <cuda.h>
#include <cuda_runtime.h>

#include "pm_sampling.h"

#ifndef MAT_N
#define MAT_N 100
#endif

#ifndef TILE
#define TILE 32
#endif

// ============================================================================
// GEMM Kernel (from matmult.cu)
// ============================================================================
__global__ void multMatrices(const float (*A)[MAT_N], const float (*B)[MAT_N], float (*C)[MAT_N])
{
    __shared__ float rowA[TILE][TILE];
    __shared__ float colB[TILE][TILE];

    int col = threadIdx.x + blockIdx.x * blockDim.x;
    int row = threadIdx.y + blockIdx.y * blockDim.y;

    float sum = 0.0f;

    for (int n = 0; n < (MAT_N + TILE - 1) / TILE; n++)
    {
        int tileCol = threadIdx.x + n * blockDim.x;
        int tileRow = threadIdx.y + n * blockDim.y;

        rowA[threadIdx.y][threadIdx.x] = (row < MAT_N && tileCol < MAT_N) ? A[row][tileCol] : 0.0f;
        colB[threadIdx.y][threadIdx.x] = (tileRow < MAT_N && col < MAT_N) ? B[tileRow][col] : 0.0f;

        __syncthreads();

        #pragma unroll
        for (int i = 0; i < TILE; i++)
        {
            sum += rowA[threadIdx.y][i] * colB[i][threadIdx.x];
        }

        __syncthreads();
    }

    if (row < MAT_N && col < MAT_N)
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
    float (*h_A)[MAT_N] = nullptr;
    float (*h_B)[MAT_N] = nullptr;
    float (*h_C)[MAT_N] = nullptr;

    float (*d_A)[MAT_N] = nullptr;
    float (*d_B)[MAT_N] = nullptr;
    float (*d_C)[MAT_N] = nullptr;

    size_t m_size = static_cast<size_t>(MAT_N) * MAT_N * sizeof(float);
    dim3 m_threadsPerBlock;
    dim3 m_numBlocks;

    cudaEvent_t m_start, m_stop;

public:
    GemmWorkLoad() :
        m_threadsPerBlock(TILE, TILE),
        m_numBlocks((MAT_N + TILE - 1) / TILE, (MAT_N + TILE - 1) / TILE)
    {}

    ~GemmWorkLoad() {}

    void SetUp()
    {
        h_A = new float[MAT_N][MAT_N];
        h_B = new float[MAT_N][MAT_N];
        h_C = new float[MAT_N][MAT_N]();

        srand(42); // Fixed seed for reproducibility across Pass 1 and Pass 2
        for (int i = 0; i < MAT_N; i++)
        {
            for (int j = 0; j < MAT_N; j++)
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
        double gflops = ((2.0 * MAT_N * MAT_N * MAT_N) / ms) / 1e6;
        printf("\n[GEMM MAT_N=%d, TILE=%d] Elapsed time = %.6f ms, GFLOPS/s = %.2f\n",
               MAT_N, TILE, ms, gflops);
    }

    int Verify()
    {
        float allowed = 0.01f;
        for (int i = 0; i < MAT_N; i++)
        {
            for (int j = 0; j < MAT_N; j++)
            {
                float result = 0.0f;
                for (int k = 0; k < MAT_N; k++)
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

        if (MAT_N <= 100)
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
// CUPTI PM Sampling Setup & CSV Export
// ============================================================================
struct ParsedArgs
{
    int deviceIndex = 0;
    int queryBaseMetrics = 0;
    int queryMetricProperties = 0;
    std::string chipName;
    std::string outputCsv = "pm_sampling_output.csv";
    uint64_t samplingInterval = 2000;              // GPU SYSCLK cycles (override with -i)
    size_t hardwareBufferSize = 512 * 1024 * 1024; // 512MB
    uint64_t maxSamples = 10000;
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
void WriteTrimmedCsv(
    const std::string& filename,
    const std::vector<const char *>& metricsList,
    const std::vector<std::vector<double>>& samples
);
CUptiResult DrainSamplesOnce(
    std::vector<uint8_t>& counterDataImage,
    std::vector<const char *>& metricsList,
    CuptiPmSampling& cuptiPmSamplingTarget,
    CUpti_Profiler_Host_Object* pHostObject,
    std::vector<std::vector<double>>& collectedSamples
);
void DecodeCounterData(
    std::vector<uint8_t>& counterDataImage,
    std::vector<const char *> metricsList,
    CuptiPmSampling& cuptiPmSamplingTarget,
    CUpti_Profiler_Host_Object* pHostObject,
    std::vector<std::vector<double>>& collectedSamples,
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

    // Use pmSamplingHost to build the config image
    CuptiProfilerHost pmSamplingHost;
    pmSamplingHost.SetUp(chipName, counterAvailibilityImage);

    std::vector<uint8_t> configImage;
    CUPTI_API_CALL(pmSamplingHost.CreateConfigImage(args.metrics, configImage));

    // Create a direct CUPTI Profiler Host object for evaluating raw sample values into our CSV buffer
    CUpti_Profiler_Host_Initialize_Params hostInitParams {CUpti_Profiler_Host_Initialize_Params_STRUCT_SIZE};
    hostInitParams.profilerType = CUPTI_PROFILER_TYPE_PM_SAMPLING;
    hostInitParams.pChipName = chipName.c_str();
    hostInitParams.pCounterAvailabilityImage = counterAvailibilityImage.data();
    CUPTI_API_CALL(cuptiProfilerHostInitialize(&hostInitParams));
    CUpti_Profiler_Host_Object* pHostObject = hostInitParams.pHostObject;

    CuptiPmSampling cuptiPmSamplingTarget;
    cuptiPmSamplingTarget.SetUp(args.deviceIndex);

    // 1. Set up GEMM workload & run 1 warmup launch before sampling
    GemmWorkLoad gemmWorkLoad;
    gemmWorkLoad.SetUp();
    RUNTIME_API_CALL(gemmWorkLoad.LaunchKernel(false));
    RUNTIME_API_CALL(cudaDeviceSynchronize());

    // 2. Enable PM sampling and configure interval (in GPU SYSCLK cycles)
    CUPTI_API_CALL(cuptiPmSamplingTarget.EnablePmSampling(args.deviceIndex));
    CUPTI_API_CALL(cuptiPmSamplingTarget.SetConfig(configImage, args.hardwareBufferSize, args.samplingInterval));

    // 3. Create counter data image
    std::vector<uint8_t> counterDataImage;
    CUPTI_API_CALL(cuptiPmSamplingTarget.CreateCounterDataImage(args.maxSamples, args.metrics, counterDataImage));


    // 4. Launch the decode thread
    std::vector<std::vector<double>> collectedSamples;
    collectedSamples.reserve(args.maxSamples);

    stopDecodeThread = false;
    CUptiResult threadFuncResult = CUPTI_SUCCESS;
    std::thread decodeThread(
        DecodeCounterData,
        std::ref(counterDataImage),
        std::ref(args.metrics),
        std::ref(cuptiPmSamplingTarget),
        pHostObject,
        std::ref(collectedSamples),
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
    CUPTI_API_CALL(DrainSamplesOnce(counterDataImage, args.metrics, cuptiPmSamplingTarget, pHostObject, collectedSamples));

    // 7. Trim leading/trailing zero samples and write CSV
    WriteTrimmedCsv(args.outputCsv, args.metrics, collectedSamples);
    gemmWorkLoad.PrintTiming();

    // 8. Disable PM sampling and clean up
    CUPTI_API_CALL(cuptiPmSamplingTarget.DisablePmSampling());
    cuptiPmSamplingTarget.TearDown();

    CUpti_Profiler_Host_Deinitialize_Params hostDeinitParams {CUpti_Profiler_Host_Deinitialize_Params_STRUCT_SIZE};
    hostDeinitParams.pHostObject = pHostObject;
    CUPTI_API_CALL(cuptiProfilerHostDeinitialize(&hostDeinitParams));

    pmSamplingHost.TearDown();
    gemmWorkLoad.TearDown();

    return 0;
}

void WriteTrimmedCsv(
    const std::string& filename,
    const std::vector<const char *>& metricsList,
    const std::vector<std::vector<double>>& samples)
{
    constexpr double EPS = 1e-12;

    // Prefer an instruction or active-cycle column as the active-kernel indicator if present;
    // otherwise treat a sample as non-zero if ANY requested metric is non-zero.
    int activityCol = -1;
    for (size_t i = 0; i < metricsList.size(); ++i)
    {
        std::string name(metricsList[i]);
        if (name.find("inst_executed") != std::string::npos ||
            name.find("cycles_active") != std::string::npos)
        {
            activityCol = static_cast<int>(i);
            break;
        }
    }

    auto isZeroRow = [&](const std::vector<double>& row) -> bool {
        if (activityCol >= 0)
        {
            double v = row[activityCol];
            return std::isnan(v) || std::fabs(v) <= EPS;
        }
        for (double v : row)
        {
            if (!std::isnan(v) && std::fabs(v) > EPS) return false;
        }
        return true;
    };

    size_t firstNonZero = 0;
    while (firstNonZero < samples.size() && isZeroRow(samples[firstNonZero]))
    {
        ++firstNonZero;
    }

    size_t lastNonZero = samples.size();
    while (lastNonZero > firstNonZero && isZeroRow(samples[lastNonZero - 1]))
    {
        --lastNonZero;
    }

    std::ofstream out(filename);
    if (!out.is_open())
    {
        std::cerr << "Error: Could not open CSV output file: " << filename << std::endl;
        return;
    }

    // Header: one column per CLI metric
    for (size_t c = 0; c < metricsList.size(); ++c)
    {
        if (c > 0) out << ",";
        out << metricsList[c];
    }
    out << "\n";

    // Data rows: trimmed [firstNonZero, lastNonZero)
    out << std::fixed << std::setprecision(6);
    for (size_t r = firstNonZero; r < lastNonZero; ++r)
    {
        for (size_t c = 0; c < samples[r].size(); ++c)
        {
            if (c > 0) out << ",";
            double val = std::isnan(samples[r][c]) ? 0.0 : samples[r][c];
            out << val;
        }
        out << "\n";
    }
    out.close();

    printf("Collected %zu total samples -> wrote %zu trimmed samples (indices %zu..%zu) to %s\n",
           samples.size(),
           (lastNonZero > firstNonZero) ? (lastNonZero - firstNonZero) : 0,
           firstNonZero,
           (lastNonZero > firstNonZero) ? (lastNonZero - 1) : 0,
           filename.c_str());
}

CUptiResult DrainSamplesOnce(
    std::vector<uint8_t>& counterDataImage,
    std::vector<const char *>& metricsList,
    CuptiPmSampling& cuptiPmSamplingTarget,
    CUpti_Profiler_Host_Object* pHostObject,
    std::vector<std::vector<double>>& collectedSamples)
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
        std::vector<double> metricValues(metricsList.size(), 0.0);

        CUpti_Profiler_Host_EvaluateToGpuValues_Params evalParams {CUpti_Profiler_Host_EvaluateToGpuValues_Params_STRUCT_SIZE};
        evalParams.pHostObject = pHostObject;
        evalParams.pCounterDataImage = counterDataImage.data();
        evalParams.counterDataImageSize = counterDataImage.size();
        evalParams.ppMetricNames = metricsList.data();
        evalParams.numMetrics = metricsList.size();
        evalParams.rangeIndex = sampleIndex;
        evalParams.pMetricValues = metricValues.data();

        result = cuptiProfilerHostEvaluateToGpuValues(&evalParams);
        if (result != CUPTI_SUCCESS) return result;

        collectedSamples.push_back(std::move(metricValues));
    }

    return cuptiPmSamplingTarget.ResetCounterDataImage(counterDataImage);
}

void DecodeCounterData(
    std::vector<uint8_t>& counterDataImage,
    std::vector<const char *> metricsList,
    CuptiPmSampling& cuptiPmSamplingTarget,
    CUpti_Profiler_Host_Object* pHostObject,
    std::vector<std::vector<double>>& collectedSamples,
    CUptiResult& result)
{
    while (!stopDecodeThread)
    {
        result = DrainSamplesOnce(counterDataImage, metricsList, cuptiPmSamplingTarget, pHostObject, collectedSamples);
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
    printf("    Collection        : ./pm_sampling -d <deviceIndex> -i <sysclk_cycles> -o <out.csv> -m <m1,m2,...>\n");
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
        else if (arg == "--output" || arg == "-o")             args.outputCsv = std::string(argv[++i]);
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
