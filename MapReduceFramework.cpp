/******************************
 *         Includes
******************************/
#include "MapReduceFramework.h"
#include "MapReduceClient.h"
#include <iostream>
#include <pthread.h>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <vector>

/****************************************
 *         Error Messages and Constants
 ****************************************/
#define SYS_ERROR "system error: "
#define FAIL 1

/******************************
 *        Structs
 ******************************/

struct ThreadContext;
struct JobContext{
    const MapReduceClient* client; // The client
    std::vector<pthread_t> threads; // All threads.
    std::vector<ThreadContext> contexts; // Pointer to the contexts vector

    // Input variables
    const InputVec* inputVec; // Input vec
    pthread_mutex_t input_mutex; // Mutex for the input.

    // Output variables
    OutputVec* outputVec; // Output vec
    pthread_mutex_t output_mutex; // Mutex for the output.
    pthread_mutex_t reduce_mutex;

    std::atomic<uint64_t> atomic_state_and_progress;
    std::atomic<int> input_size;
    std::atomic<int> shuffle_index;
    std::atomic<int> mup_index;

    // Barrier
    pthread_mutex_t barrier_mutex;
    pthread_cond_t cv;
    int numThreads;
    std::atomic<int> thread_barrier_counter;

    // Intermediary elements
    std::atomic<int> num_intermediary_elements;
    std::vector<IntermediateVec> intermediate;
    pthread_mutex_t wait_mutex;

    // Shuffle
    std::vector<IntermediateVec> queue;
    std::atomic<long unsigned int> queueSize;

    std::atomic< int > waitForJobFlag;
};

struct ThreadContext {
    int threadID;
    long unsigned int old_value;
    JobContext* jobContext;
};

/******************************
 *      Functions Def
******************************/
void barrier(JobHandle job);
void shufflePhase(ThreadContext* thread_context);
void* runMapReduceJob(void* arg);
K2* findMaxKey(JobContext* job_context);
void mutex_lock(pthread_mutex_t* mutex, JobContext* job_context);
void mutex_unlock(pthread_mutex_t* mutex, JobContext* job_context);
void mapPhase(ThreadContext* threadContext);
void reducePhase(ThreadContext* threadContext);
IntermediateVec creatVec(JobContext* job_context, K2* max_key);
void jobContextInit(const MapReduceClient& client,
                    const InputVec& inputVec, OutputVec& outputVec,
                    int multiThreadLevel, JobContext* jobContext);
void initializeThreads(JobContext *jobContext, int multiThreadLevel);
void exit_func(JobContext * jobContext);

/******************************
 *  Help Functions Implementation
******************************/
/**
 * @brief Cleans up resources and exits the program in case of failure.
 * @param jobContext Pointer to the JobContext structure.
 */
void exit_func(JobContext * jobContext) {
  if (pthread_mutex_destroy(&jobContext->input_mutex) != 0
      || pthread_mutex_destroy(&jobContext->output_mutex) != 0
      || pthread_mutex_destroy(&jobContext->wait_mutex) != 0
      || pthread_mutex_destroy(&jobContext->barrier_mutex) != 0) {
      std::cout<< SYS_ERROR<<"error on destroy mutex."<<std::endl;
      exit(FAIL);
  }
  if (pthread_cond_destroy(&jobContext->cv) != 0) {
      std::cout<< SYS_ERROR<<"error on destroy cv."<<std::endl;
      exit(FAIL);
  }
  delete jobContext;
  exit(FAIL);
}
/**
 * @brief Locks a mutex and handles errors.
 * @param mutex Pointer to the mutex to lock.
 * @param job_context Pointer to the JobContext structure.
 */
void mutex_lock(pthread_mutex_t* mutex,JobContext* job_context) {
  if (pthread_mutex_lock(mutex)) {
      std::cout<< SYS_ERROR<<"pthread mutex lock failed."<<std::endl;
      exit_func (job_context);
  }
}
/**
 * @brief Unlocks a mutex and handles errors.
 * @param mutex Pointer to the mutex to unlock.
 * @param job_context Pointer to the JobContext structure.
 */
void mutex_unlock(pthread_mutex_t* mutex,JobContext* job_context) {
  if (pthread_mutex_unlock(mutex)) {
      std::cout<< SYS_ERROR<<"pthread mutex unlock failed."<<std::endl;
      exit_func (job_context);
  }
}
/**
 * @brief Initializes the JobContext structure.
 * @param client Reference to the MapReduceClient.
 * @param inputVec Reference to the input vector.
 * @param outputVec Reference to the output vector.
 * @param multiThreadLevel Number of threads to use.
 * @param jobContext Pointer to the JobContext structure.
 */
void jobContextInit(const MapReduceClient& client, const InputVec& inputVec, OutputVec& outputVec, int multiThreadLevel, JobContext* jobContext) {
    jobContext->client = &client;
    jobContext->inputVec = &inputVec;
    jobContext->outputVec = &outputVec;
    jobContext->input_size = inputVec.size();

    jobContext->shuffle_index = 0;
    jobContext->atomic_state_and_progress = 0;
    jobContext->mup_index = 0;

    jobContext->numThreads = multiThreadLevel;
    jobContext->num_intermediary_elements = 0;
    jobContext->queueSize = 0;

    jobContext->thread_barrier_counter = 0;
    jobContext->intermediate.resize(multiThreadLevel);
    jobContext->waitForJobFlag = 0;

    if (pthread_mutex_init(&jobContext->input_mutex, nullptr) != 0
        || pthread_mutex_init(&jobContext->output_mutex, nullptr) != 0
        || pthread_mutex_init(&jobContext->wait_mutex, nullptr) != 0
        || pthread_mutex_init(&jobContext->barrier_mutex, nullptr) != 0
        || pthread_mutex_init (&jobContext->reduce_mutex,nullptr) != 0 ) {
        std::cout<< SYS_ERROR<<"error on init mutex."<<std::endl;
        exit_func (jobContext);
    }
    if (pthread_cond_init(&jobContext->cv, nullptr) != 0) {
        std::cout<< SYS_ERROR<<"error on init cv."<<std::endl;
        exit_func (jobContext);
    }
}
/**
 * @brief Initializes the threads for the job.
 * @param jobContext Pointer to the JobContext structure.
 * @param multiThreadLevel Number of threads to use.
 */
void initializeThreads(JobContext *jobContext, int multiThreadLevel) {
    jobContext->threads.resize(multiThreadLevel);
    jobContext->contexts.resize(multiThreadLevel);
    for (int i = 0; i < multiThreadLevel; ++i) {
        jobContext->contexts[i].threadID = i;
        jobContext->contexts[i].jobContext = jobContext;
        jobContext->contexts[i].old_value = 0;
    }

    for (int i = 0; i < multiThreadLevel; ++i) {
        if (pthread_create(&jobContext->threads[i], nullptr, runMapReduceJob, (void *)
        &jobContext->contexts[i]) != 0) {
            std::cout<< SYS_ERROR<<"error on creating threads."<<std::endl;
            exit_func (jobContext);
        }
    }
}

/**
 * @brief Implements a barrier for synchronizing threads.
 * @param job JobHandle to the job context.
 */
void barrier(JobHandle job) {
  auto *threadContext = static_cast<ThreadContext *>(job);
  mutex_lock(&threadContext->jobContext->barrier_mutex,threadContext->jobContext);
  if (++(threadContext->jobContext->thread_barrier_counter) < threadContext->jobContext->numThreads) {
    if (pthread_cond_wait(&threadContext->jobContext->cv, &threadContext->jobContext->barrier_mutex) != 0) {
        std::cout<< SYS_ERROR<<"on pthread_cond_wait"<<std::endl;
        exit_func(threadContext->jobContext);
    }
  } else {
    threadContext->jobContext->thread_barrier_counter.store(0);
    if (pthread_cond_broadcast(&threadContext->jobContext->cv) != 0) {
        std::cout<< SYS_ERROR<<"on pthread_cond_broadcast."<<std::endl;
        exit_func(threadContext->jobContext);
    }
  }
  mutex_unlock(&threadContext->jobContext->barrier_mutex,threadContext->jobContext);
}

void emit2(K2* key, V2* value, void* context) {
  auto *threadContext = static_cast<ThreadContext *>(context);
  threadContext->jobContext->intermediate[threadContext->threadID].emplace_back(key, value);
  threadContext->jobContext->num_intermediary_elements++;
}

void emit3(K3* key, V3* value, void* context) {
  auto *threadContext = static_cast<ThreadContext *>(context);
  mutex_lock(&threadContext->jobContext->output_mutex,threadContext->jobContext);
  threadContext->jobContext->outputVec->emplace_back(key, value);
  mutex_unlock(&threadContext->jobContext->output_mutex,threadContext->jobContext);
}


/**
 * @brief Runs the MapReduce job on a separate thread.
 * @param arg Pointer to the ThreadContext structure.
 * @return void*
 */
void* runMapReduceJob(void* arg) {
  auto* threadContext = static_cast<ThreadContext*>(arg);
  auto* jobContext = threadContext->jobContext;
  //map phase
  mapPhase(threadContext);

  // Sort intermediate results for this thread
  std::sort(jobContext->intermediate[threadContext->threadID].begin(), jobContext->intermediate
  [threadContext->threadID].end());

  //Barrier
  barrier(threadContext);

  //Shuffle phase
  if (threadContext->threadID == 0) {
    (threadContext->jobContext->atomic_state_and_progress) = ((static_cast<uint64_t>
    (SHUFFLE_STAGE) << 62) |(static_cast<uint64_t>(threadContext->jobContext->num_intermediary_elements.load())));

    shufflePhase(threadContext);

    (jobContext->atomic_state_and_progress) = ((static_cast<uint64_t>(REDUCE_STAGE) << 62) |
                                               (static_cast<uint64_t>(jobContext->num_intermediary_elements
                                                   .load())));
  }
  //Barrier
  barrier(threadContext);

  //Reduce phase
  reducePhase(threadContext);
  return nullptr;
}

/**
 * @brief Executes the map phase of the MapReduce job.
 * @param threadContext Pointer to the ThreadContext structure.
 */
void mapPhase(ThreadContext* threadContext) {
    (threadContext->jobContext->atomic_state_and_progress) |= ((static_cast<uint64_t>(MAP_STAGE) << 62) |
                                                               (static_cast<uint64_t>
                                                               (threadContext->jobContext->input_size)));
    while (true) {
        mutex_lock(&threadContext->jobContext->input_mutex,
                   threadContext->jobContext);
        threadContext-> old_value = threadContext->jobContext->mup_index++;
        mutex_unlock(&threadContext->jobContext->input_mutex,
                     threadContext->jobContext);
        if (threadContext->old_value >= threadContext->jobContext->inputVec->size()){
            break;
        }
        InputPair inputPair = (*threadContext->jobContext->inputVec)[threadContext->old_value];
        threadContext->jobContext->client->map(inputPair.first, inputPair.second, threadContext);
        threadContext->jobContext->atomic_state_and_progress.fetch_add(1ul << 31);
    }
}

/**
 * @brief Shuffles the intermediate vectors.
 * @param thread_context Pointer to the ThreadContext structure.
 */
void shufflePhase(ThreadContext* thread_context) {
  auto* job_context = thread_context->jobContext;
  K2* max_key = nullptr;
  while (true) {
    max_key = findMaxKey(job_context);
    if (max_key == nullptr) {
      break;  // All vectors are empty.
    }
    IntermediateVec new_vec = creatVec(job_context, max_key);
    if (!new_vec.empty()) {
      job_context->queue.push_back(new_vec);
      job_context->queueSize++;
      job_context->atomic_state_and_progress.fetch_add((uint64_t)(new_vec.size()) << 31);
    }
  }
}
/**
 * @brief Finds the maximum key in the intermediate vectors.
 * @param job_context Pointer to the JobContext structure.
 * @return K2* Pointer to the maximum key.
 */
K2* findMaxKey(JobContext* job_context) {
    K2* max_key = nullptr;
    for (const auto& vec : job_context->intermediate) {
        if (!vec.empty()) {
            if (max_key == nullptr || *max_key < *(vec.back().first)) {
                max_key = vec.back().first;
            }
        }
    }
    return max_key;
}


/**
 * @brief Creates a vector of intermediate elements with the same key.
 * @param job_context Pointer to the JobContext structure.
 * @param max_key Pointer to the maximum key.
 * @return IntermediateVec Vector of intermediate elements with the same key.
 */
IntermediateVec creatVec(JobContext* job_context, K2* max_key) {
    IntermediateVec new_vec;
    for (auto& vec : job_context->intermediate) {
        auto it = std::remove_if(vec.begin(), vec.end(),
                                 [&new_vec, max_key](IntermediatePair& pair) {
                                     if (!(*pair.first < *max_key) && !(*max_key < *pair.first)) {
                                         new_vec.push_back(pair);
                                         return true;
                                     }
                                     return false;
                                 });
        vec.erase(it, vec.end());
    }
    return new_vec;
}


/**
 * @brief Executes the reduce phase of the MapReduce job.
 * @param threadContext Pointer to the ThreadContext structure.
 */
void reducePhase(ThreadContext* threadContext) {
    while (true){
        mutex_lock (&threadContext->jobContext->reduce_mutex,
                    threadContext->jobContext);
        threadContext-> old_value = threadContext->jobContext->shuffle_index++;
        mutex_unlock (&threadContext->jobContext->reduce_mutex,
                      threadContext->jobContext);
        if (threadContext->old_value >= threadContext->jobContext->queueSize){
            break;
        }
        const IntermediateVec *vecToReduce = &(threadContext->jobContext->queue)[threadContext->old_value];
        threadContext->jobContext->client->reduce(vecToReduce, threadContext);
        threadContext->jobContext->atomic_state_and_progress.fetch_add((uint64_t)(vecToReduce->size())<< 31);
    }
}

JobHandle startMapReduceJob(const MapReduceClient& client, const InputVec& inputVec, OutputVec& outputVec, int multiThreadLevel) {
  auto *jobContext = new JobContext;
  jobContextInit(client, inputVec, outputVec, multiThreadLevel, jobContext);
  initializeThreads(jobContext, multiThreadLevel);
  return (JobHandle) jobContext;
}

void closeJobHandle(JobHandle job) {
  auto* jobContext = static_cast<JobContext *>(job);
    if (jobContext->waitForJobFlag >= 1){
        return;
    }
  waitForJob (jobContext);
  if (pthread_mutex_destroy(&jobContext->input_mutex) != 0
      || pthread_mutex_destroy(&jobContext->output_mutex) != 0
      || pthread_mutex_destroy(&jobContext->wait_mutex) != 0
      || pthread_mutex_destroy(&jobContext->barrier_mutex) != 0
      || pthread_mutex_destroy (&jobContext->reduce_mutex) != 0 ) {
      std::cout<< SYS_ERROR<<"error on destroy mutex."<<std::endl;
      exit(FAIL);
  }
  if (pthread_cond_destroy(&jobContext->cv) != 0) {
      std::cout<< SYS_ERROR<<"error on destroy cv."<<std::endl;
      exit(FAIL);
  }
  delete jobContext;
}

void waitForJob(JobHandle job) {
  auto* jobContext = static_cast<JobContext *>(job);
  if (jobContext->waitForJobFlag++ >= 1){
      return;
  }
  mutex_lock(&jobContext->wait_mutex,jobContext);
//  jobContext->waitForJobFlag = true;
  for (unsigned long thread : jobContext->threads) {
    if (pthread_join(thread, nullptr) != 0) {
        std::cout<< SYS_ERROR<<"error on joining threads."<<std::endl;
        exit_func (jobContext);
    }
  }
  mutex_unlock(&jobContext->wait_mutex,jobContext);
}

void getJobState(JobHandle job, JobState* state) {
  auto jobContext = static_cast<JobContext *> (job);
  uint64_t currentJobState = (jobContext->atomic_state_and_progress);
  state->stage = static_cast<stage_t> (currentJobState >> 62 & 3);
  uint32_t processedKeys = (currentJobState >> 31 & INT32_MAX);
  uint32_t totalKeys = (currentJobState & INT32_MAX);
  state->percentage = state->stage ? (static_cast<float>(processedKeys) /
                                      static_cast<float>(totalKeys) * 100) : 0;
}