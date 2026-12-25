// Derived from libvmaf (https://github.com/Netflix/vmaf), whose CUDA feature
// extractors are Copyright 2016-2023 Netflix, Inc. and Copyright 2021 NVIDIA
// Corporation, licensed under the BSD+Patent License
// (https://opensource.org/licenses/BSDplusPatent); see
// LICENSE at the root of this repository.
//
// The shaders' pipelines and the passes that use them.
#include "context.h"
#include "shaders_spv.h"

const char *shader_name(int shader) { return kShaders[shader].name; }

namespace vv {

Pipelines::~Pipelines()
{
    if (!gpu.device)
        return;
    const DeviceApi &vk = gpu.vk;
    for (Pipeline &pipeline : items) {
        if (pipeline.pipeline) vk.vkDestroyPipeline(gpu.device, pipeline.pipeline, nullptr);
        for (const auto &version : pipeline.versions)
            vk.vkDestroyPipeline(gpu.device, version.second, nullptr);
        if (pipeline.layout) vk.vkDestroyPipelineLayout(gpu.device, pipeline.layout, nullptr);
        if (pipeline.setLayout) vk.vkDestroyDescriptorSetLayout(gpu.device, pipeline.setLayout, nullptr);
        if (pipeline.module) vk.vkDestroyShaderModule(gpu.device, pipeline.module, nullptr);
    }
}

// The pipeline made for `shader` and these push constants (a specialized
// shader's for these values of its constants' words; another's for any),
// or none yet.
VkPipeline Pipelines::find(int shader, const std::vector<uint32_t> &words) const
{
    const Pipeline &pipeline = items[shader];
    if (!pipeline.specialized)
        return pipeline.pipeline;
    for (const auto &version : pipeline.versions)
        if (version.first == words)
            return version.second;
    return VK_NULL_HANDLE;
}

// Compiles `shader` for these push constants (its specialization constants,
// constant k: word k, where it has any).
VkResult Pipelines::compile_one(int shader, const std::vector<uint32_t> &words, VkPipeline *out) const
{
    const DeviceApi &vk = gpu.vk;
    const Pipeline &pipeline = items[shader];
    VkComputePipelineCreateInfo info = { VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
    info.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    info.stage.module = pipeline.module;
    info.stage.pName = "main";
    VkPipelineShaderStageRequiredSubgroupSizeCreateInfoEXT required = {
        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO_EXT };
    if (gpu.subgroupSizeControl && subgroupSizes[shader]) {
        required.requiredSubgroupSize = subgroupSizes[shader];
        info.stage.pNext = &required;
    }
    std::vector<VkSpecializationMapEntry> entries(words.size());
    for (uint32_t k = 0; k < (uint32_t)words.size(); ++k)
        entries[k] = { k, 4 * k, 4 };
    const VkSpecializationInfo specialization = { (uint32_t)words.size(), entries.data(), words.size() * 4,
                                                  words.data() };
    if (pipeline.specialized)
        info.stage.pSpecializationInfo = &specialization;
    info.layout = pipeline.layout;
    if (!gpu.statsFile.empty())
        info.flags |= VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR | VK_PIPELINE_CREATE_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR;
    return vk.vkCreateComputePipelines(gpu.device, gpu.pipelineCache, 1, &info, nullptr, out);
}

// Every pass's pipeline: those not made yet compiled (a specialized shader
// anew for each set of values of its constants, which may follow the picture's
// size, or once for its pushed passes), then given to the passes.
// One at a time in the process: NVIDIA's driver crashed inside
// vkCreateComputePipelines (an access violation in nvoglv64.dll) while these
// were compiled a thread each, although the calls may run at once. One at a
// time costs nothing where the driver's shader cache has the pipelines, and
// up to a second for a size it has not met (a 10-bit VMAF context near 4K on
// an RTX 5090: 0.65 s instead of 0.18 s). Not threads again, on any GPU's
// driver: 71b7b9be made it one at a time after two such crashes in
// VideoMetricsLab's golden suite (driver 616.92), which 1,600 threaded
// creations then did not reproduce, so no measurement can show threads safe.
int Pipelines::compile(const std::vector<Pass *> &passes)
{
    struct Job { int shader; std::vector<uint32_t> words; VkPipeline made = VK_NULL_HANDLE; VkResult result = VK_SUCCESS; };
    std::vector<Job> jobs;
    // A pass's words that its shader's specialization constants take (the
    // others 0: they do not change the code).
    auto words_of = [&](const Pass &pass) {
        const Pipeline &pipeline = items[pass.shader];
        if (!pipeline.specialized)
            return std::vector<uint32_t>();
        if (pass.pushed && pipeline.canPush) {  // kPushed (params.slang) 1, the parameters not used
            std::vector<uint32_t> words(33);
            words[32] = 1;
            return words;
        }
        std::vector<uint32_t> words(pass.constants, pass.constants + pass.constantBytes / 4);
        for (uint32_t k = 0; k < (uint32_t)words.size(); ++k)
            if (!((pipeline.specIds >> k) & 1))
                words[k] = 0;
        return words;
    };
    for (const Pass *pass : passes) {
        const std::vector<uint32_t> words = words_of(*pass);
        if (find(pass->shader, words))
            continue;
        bool queued = false;
        for (const Job &job : jobs)
            queued = queued || (job.shader == pass->shader && job.words == words);
        if (!queued)
            jobs.push_back({ pass->shader, words });
    }
    {
        static std::mutex compiling;  // every context's, in this process
        const std::lock_guard<std::mutex> lock(compiling);
        if (gpu.statsFile.empty() && jobs.size() > 1) {
            const size_t n = jobs.size();
            std::vector<VkComputePipelineCreateInfo> infos(n);
            std::vector<VkPipelineShaderStageRequiredSubgroupSizeCreateInfoEXT> required(n);
            std::vector<std::vector<VkSpecializationMapEntry>> entries(n);
            std::vector<VkSpecializationInfo> specs(n);
            std::vector<VkPipeline> handles(n, VK_NULL_HANDLE);
            for (size_t i = 0; i < n; ++i) {
                const Pipeline &pipeline = items[jobs[i].shader];
                VkComputePipelineCreateInfo &info = infos[i];
                info = { VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
                info.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
                info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
                info.stage.module = pipeline.module;
                info.stage.pName = "main";
                if (gpu.subgroupSizeControl && subgroupSizes[jobs[i].shader]) {
                    required[i] = { VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO_EXT };
                    required[i].requiredSubgroupSize = subgroupSizes[jobs[i].shader];
                    info.stage.pNext = &required[i];
                }
                if (pipeline.specialized) {
                    entries[i].resize(jobs[i].words.size());
                    for (uint32_t k = 0; k < (uint32_t)jobs[i].words.size(); ++k)
                        entries[i][k] = { k, 4 * k, 4 };
                    specs[i] = { (uint32_t)jobs[i].words.size(), entries[i].data(), jobs[i].words.size() * 4,
                                 jobs[i].words.data() };
                    info.stage.pSpecializationInfo = &specs[i];
                }
                info.layout = pipeline.layout;
            }
            const VkResult batch =
                gpu.vk.vkCreateComputePipelines(gpu.device, gpu.pipelineCache, (uint32_t)n, infos.data(), nullptr, handles.data());
            for (size_t i = 0; i < n; ++i) {
                jobs[i].made = handles[i];
                jobs[i].result = handles[i] ? VK_SUCCESS : (batch != VK_SUCCESS ? batch : VK_ERROR_UNKNOWN);
            }
        } else {
            for (Job &job : jobs)
                job.result = compile_one(job.shader, job.words, &job.made);
        }
    }
    int error = 0;
    for (Job &job : jobs) {
        Pipeline &pipeline = items[job.shader];
        if (job.result != VK_SUCCESS) {
            if (!error)
                error = fail(-1, std::string("the GPU driver could not compile the shader ") + kShaders[pipeline.code].name);
            continue;
        }
        if (pipeline.specialized)
            pipeline.versions.emplace_back(job.words, job.made);
        else
            pipeline.pipeline = job.made;
        if (!gpu.statsFile.empty())
            write_stats(kShaders[pipeline.code].name, job.made);
    }
    for (Pass *pass : passes)
        pass->pipeline = find(pass->shader, words_of(*pass));
    return error;
}

// The shader whose code is taken for `shader` where the GPU sums 64-bit
// integers over a subgroup itself: ADM's fused passes (8 to 10 % slower on an
// RTX 5090 with sums of 32 bits) and CIEDE2000's with such sums, the others
// themselves.
static int with_sum64(int shader)
{
    switch (shader) {
    case kShader_adm_fused_0_8: return kShader_adm_fused_0_8_sum64;
    case kShader_adm_fused_0_16: return kShader_adm_fused_0_16_sum64;
    case kShader_adm_fused_0_8_img: return kShader_adm_fused_0_8_img_sum64;
    case kShader_adm_fused_0_16_img: return kShader_adm_fused_0_16_img_sum64;
    case kShader_adm_fused: return kShader_adm_fused_sum64;
    case kShader_adm_fused_next: return kShader_adm_fused_next_sum64;
    case kShader_ciede_8: return kShader_ciede_8_sum64;
    case kShader_ciede_16: return kShader_ciede_16_sum64;
    default: return shader;
    }
}

// The shader's module and layouts, and whether it has specialization
// constants: a SpecId decoration (OpDecorate, opcode 71, four words,
// decoration 1) anywhere in it.
int Pipelines::make_layouts(int shader, uint32_t bindings)
{
    const DeviceApi &vk = gpu.vk;
    Pipeline &pipeline = items[shader];
    pipeline.bindings = bindings;
    // And the bindings it only reads: variables decorated NonWritable (24)
    // and Binding (33), by their ids.
    pipeline.code = gpu.subgroupSum64 ? with_sum64(shader) : shader;
    const auto &spirv = kShaders[pipeline.code];
    const uint32_t *code = spirv.code;
    std::vector<std::pair<uint32_t, uint32_t>> bindingOf;  // id, binding
    std::vector<uint32_t> nonWritable;
    for (size_t at = 5; at < spirv.bytes / 4;) {
        const uint32_t length = code[at] >> 16, opcode = code[at] & 0xFFFF;
        if (opcode == 71 && length == 4 && code[at + 2] == 1) {
            pipeline.specialized = true;
            if (code[at + 3] < 32)
                pipeline.specIds |= 1u << code[at + 3];
            else if (code[at + 3] == 32)
                pipeline.canPush = true;
        }
        if (opcode == 71 && length == 4 && code[at + 2] == 33)
            bindingOf.emplace_back(code[at + 1], code[at + 3]);
        if (opcode == 71 && length == 3 && code[at + 2] == 24)
            nonWritable.push_back(code[at + 1]);
        at += length ? length : 1;
    }
    for (const auto &[id, binding] : bindingOf)
        if (binding < 32 && std::find(nonWritable.begin(), nonWritable.end(), id) != nonWritable.end())
            pipeline.readOnly |= 1u << binding;
    VkShaderModuleCreateInfo module = { VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO };
    module.codeSize = spirv.bytes;
    module.pCode = spirv.code;
    if (vk.vkCreateShaderModule(gpu.device, &module, nullptr, &pipeline.module) != VK_SUCCESS)
        return fail(-1, std::string("vkCreateShaderModule failed for ") + spirv.name);
    VkDescriptorSetLayoutBinding layoutBindings[kMaxBindings] = {};
    // vv_pictures' shaders: the pictures' textures (the bindings in `images`).
    uint32_t images = 0;
    if (shader == kShader_motion_v1_8_img || shader == kShader_motion_v1_16_img || shader == kShader_adm_fused_0_8_img
        || shader == kShader_adm_fused_0_16_img || shader == kShader_adm_fused_0_8_img_skip
        || shader == kShader_adm_fused_0_16_img_skip)
        images = 3;
    if (shader == kShader_cambi_front_8_img || shader == kShader_cambi_front_16_img
        || shader == kShader_cambi_front_8_1_img || shader == kShader_cambi_front_16_1_img)
        images = 1;
    if (shader == kShader_speed_dec_img)
        images = 1 | 16;
    for (uint32_t i = 0; i < bindings; ++i) {
        layoutBindings[i].binding = i;
        layoutBindings[i].descriptorType = (images >> i) & 1 ? VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE
                                                             : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        layoutBindings[i].descriptorCount = 1;
        layoutBindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo setLayout = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
    setLayout.bindingCount = bindings;
    setLayout.pBindings = layoutBindings;
    if (vk.vkCreateDescriptorSetLayout(gpu.device, &setLayout, nullptr, &pipeline.setLayout) != VK_SUCCESS)
        return fail(-1, "vkCreateDescriptorSetLayout failed");
    VkPushConstantRange range = { VK_SHADER_STAGE_COMPUTE_BIT, 0, kPushBytes };
    VkPipelineLayoutCreateInfo layout = { VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
    layout.setLayoutCount = 1;
    layout.pSetLayouts = &pipeline.setLayout;
    layout.pushConstantRangeCount = 1;
    layout.pPushConstantRanges = &range;
    if (vk.vkCreatePipelineLayout(gpu.device, &layout, nullptr, &pipeline.layout) != VK_SUCCESS)
        return fail(-1, "vkCreatePipelineLayout failed");
    return 0;
}

void Pipelines::write_stats(const char *name, VkPipeline pipeline)
{
    auto properties = (PFN_vkGetPipelineExecutablePropertiesKHR)gpu.api->vkGetDeviceProcAddr(
        gpu.device, "vkGetPipelineExecutablePropertiesKHR");
    auto statistics = (PFN_vkGetPipelineExecutableStatisticsKHR)gpu.api->vkGetDeviceProcAddr(
        gpu.device, "vkGetPipelineExecutableStatisticsKHR");
    FILE *file = fopen(gpu.statsFile.c_str(), "a");
    if (!properties || !statistics || !file) {
        if (file) fclose(file);
        return;
    }
    VkPipelineInfoKHR info = { VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR };
    info.pipeline = pipeline;
    uint32_t count = 0;
    properties(gpu.device, &info, &count, nullptr);
    std::vector<VkPipelineExecutablePropertiesKHR> executables(count, { VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR });
    properties(gpu.device, &info, &count, executables.data());
    for (uint32_t i = 0; i < count; ++i) {
        fprintf(file, "%s [%s] subgroup %u:", name, executables[i].name, executables[i].subgroupSize);
        VkPipelineExecutableInfoKHR executable = { VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR };
        executable.pipeline = pipeline;
        executable.executableIndex = i;
        uint32_t n = 0;
        statistics(gpu.device, &executable, &n, nullptr);
        std::vector<VkPipelineExecutableStatisticKHR> values(n, { VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR });
        statistics(gpu.device, &executable, &n, values.data());
        for (const VkPipelineExecutableStatisticKHR &value : values) {
            fprintf(file, " | %s=", value.name);
            switch (value.format) {
            case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_BOOL32_KHR: fprintf(file, "%u", value.value.b32); break;
            case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_INT64_KHR: fprintf(file, "%lld", (long long)value.value.i64); break;
            case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR: fprintf(file, "%llu", (unsigned long long)value.value.u64); break;
            default: fprintf(file, "%g", value.value.f64); break;
            }
        }
        fprintf(file, "\n");
        // And what the driver shows of the compiled code (its internal
        // representations), each in a file of its own beside statsFile.
        auto representations = (PFN_vkGetPipelineExecutableInternalRepresentationsKHR)gpu.api->vkGetDeviceProcAddr(
            gpu.device, "vkGetPipelineExecutableInternalRepresentationsKHR");
        uint32_t m = 0;
        if (representations && representations(gpu.device, &executable, &m, nullptr) == VK_SUCCESS && m) {
            std::vector<VkPipelineExecutableInternalRepresentationKHR> texts(
                m, { VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INTERNAL_REPRESENTATION_KHR });
            representations(gpu.device, &executable, &m, texts.data());
            std::vector<std::vector<char>> data(m);
            for (uint32_t k = 0; k < m; ++k) {
                data[k].resize(texts[k].dataSize + 1);
                texts[k].pData = data[k].data();
            }
            representations(gpu.device, &executable, &m, texts.data());
            for (uint32_t k = 0; k < m; ++k) {
                const std::string path = gpu.statsFile + "." + name + "." + std::to_string(k) + ".txt";
                if (FILE *out = fopen(path.c_str(), "wb")) {
                    fprintf(out, "%s: %s\n", texts[k].name, texts[k].description);
                    fwrite(data[k].data(), 1, texts[k].dataSize, out);
                    fclose(out);
                }
            }
        }
    }
    fclose(file);
}

PassBuilder::~PassBuilder()
{
    for (VkDescriptorPool p : pools)
        if (p)
            gpu.vk.vkDestroyDescriptorPool(gpu.device, p, nullptr);
}

// A set a pass, and one a frame slot more for each pass that reads the
// frames: allocates in 2048-set chunks and chains a new pool on exhaustion.
int PassBuilder::create_pool()
{
    const VkDescriptorPoolSize poolSizes[2] = { { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2048 * kMaxBindings },
                                                { VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 256 } };  // (vv_pictures')
    VkDescriptorPoolCreateInfo descriptorInfo = { VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
    descriptorInfo.maxSets = 2048;
    descriptorInfo.poolSizeCount = 2;
    descriptorInfo.pPoolSizes = poolSizes;
    VkDescriptorPool made = VK_NULL_HANDLE;
    if (gpu.vk.vkCreateDescriptorPool(gpu.device, &descriptorInfo, nullptr, &made) != VK_SUCCESS)
        return fail(-1, "vkCreateDescriptorPool failed");
    pools.push_back(made);
    return 0;
}

VkDescriptorSet PassBuilder::descriptor_set(int shader, const std::vector<Bound> &bound)
{
    const DeviceApi &vk = gpu.vk;
    if (pools.empty() && create_pool() != 0)
        return VK_NULL_HANDLE;
    VkDescriptorSet set = VK_NULL_HANDLE;
    VkDescriptorSetAllocateInfo allocate = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
    allocate.descriptorPool = pools.back();
    allocate.descriptorSetCount = 1;
    allocate.pSetLayouts = &pipelines[shader].setLayout;
    VkResult rc = vk.vkAllocateDescriptorSets(gpu.device, &allocate, &set);
    if (rc == VK_ERROR_OUT_OF_POOL_MEMORY || rc == VK_ERROR_FRAGMENTED_POOL) {
        if (create_pool() != 0)
            return VK_NULL_HANDLE;
        allocate.descriptorPool = pools.back();
        rc = vk.vkAllocateDescriptorSets(gpu.device, &allocate, &set);
    }
    if (rc != VK_SUCCESS)
        return VK_NULL_HANDLE;
    VkDescriptorBufferInfo infos[kMaxBindings];
    VkWriteDescriptorSet writes[kMaxBindings];
    uint32_t count = 0, binding = 0;
    for (const Bound &entry : bound) {
        if (!entry.buffer) {  // a picture's texture (kPictureBinding): bound each frame
            ++binding;
            continue;
        }
        infos[count] = { entry.buffer->buffer, entry.offset, entry.range };
        writes[count] = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET };
        writes[count].dstSet = set;
        writes[count].dstBinding = binding++;
        writes[count].descriptorCount = 1;
        writes[count].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[count].pBufferInfo = &infos[count];
        ++count;
    }
    vk.vkUpdateDescriptorSets(gpu.device, count, writes, 0, nullptr);
    return set;
}

int PassBuilder::add(std::vector<Pass> &list, int shader, std::initializer_list<Bound> bound, const void *constants,
                     uint32_t constantBytes, uint32_t gx, uint32_t gy)
{
    ++passesMade;
    if (constantBytes > sizeof(Pass::constants))  // (and a word past 31 would be no specialization constant)
        return fail(-1, "a pass's constants do not fit");
    if (bound.size() > kMaxBindings)
        return fail(-1, std::string("too many buffers bound to the shader ") + kShaders[shader].name);
    if (!pipelines[shader].module) {  // its pipeline compiled by compile_pipelines, once every pass is in
        if (int error = pipelines.make_layouts(shader, (uint32_t)bound.size()))
            return error;
    } else if (pipelines[shader].bindings != (uint32_t)bound.size()) {
        // The layout was made for the first pass's bindings: every pass of a shader binds the same number.
        return fail(-1, std::string("the shader ") + kShaders[shader].name + " is bound a different number of buffers");
    }
    Pass pass = {};
    pass.shader = shader;
    pass.set = descriptor_set(shader, std::vector<Bound>(bound));
    if (!pass.set)
        return fail(-1, "vkAllocateDescriptorSets failed");
    // Passes that read a slot's own planes through a stand-in (stands): a set
    // for each slot. (VMAF v1's give theirs with per_slot.)
    auto stand_of = [&](const Bound &entry) -> const Stand * {
        for (const Stand &stand : stands)
            if (entry.buffer && entry.buffer == stand.buffer)
                return &stand;
        return nullptr;
    };
    size_t slotCount = 0;
    for (const Bound &entry : bound)
        if (const Stand *stand = stand_of(entry))
            slotCount = stand->slots.size();
    for (size_t i = 0; i < slotCount; ++i) {
        std::vector<Bound> slotBound;
        for (const Bound &entry : bound) {
            const Stand *stand = stand_of(entry);
            slotBound.push_back(stand ? stand->slots[i] : entry);
        }
        const VkDescriptorSet set = descriptor_set(shader, slotBound);
        if (!set)
            return fail(-1, "vkAllocateDescriptorSets failed");
        pass.slotSets.push_back(set);
    }
    memcpy(pass.constants, constants, constantBytes);
    pass.constantBytes = constantBytes;
    pass.pushed = pushed;
    pass.groups[0] = gx;
    pass.groups[1] = gy;
    pass.groups[2] = 1;
    for (const Bound &entry : bound)  // by binding (a picture's texture: none)
        if (pass.boundCount < kMaxBindings)
            pass.bound[pass.boundCount++] = entry.buffer;
    for (const Pass &earlier : list)
        if (shares(earlier, pass))
            pass.level = std::max(pass.level, earlier.level + 1);
    list.push_back(pass);
    return 0;
}

// Whether two passes must not overlap: a buffer bound to both that either
// writes (binds where its shader does not mark the binding NonWritable), but
// the `unordered` ones. Two passes that only read a buffer overlap (ADM's CSF
// denominator and masking of a scale). (VMAF v0.6.1's lists: VMAF v1 records
// its own way, commit.)
bool PassBuilder::shares(const Pass &a, const Pass &b) const
{
    auto writes = [&](const Pass &pass, const Buffer *buffer) {
        for (uint32_t i = 0; i < pass.boundCount; ++i)
            if (pass.bound[i] == buffer && !((pipelines[pass.shader].readOnly >> i) & 1u))
                return true;
        return false;
    };
    for (uint32_t i = 0; i < a.boundCount; ++i) {
        const Buffer *buffer = a.bound[i];
        if (!buffer || std::find(std::begin(unordered), std::end(unordered), buffer) != std::end(unordered))
            continue;
        bool both = false;
        for (uint32_t j = 0; j < b.boundCount; ++j)
            both = both || b.bound[j] == buffer;
        if (both && (writes(a, buffer) || writes(b, buffer)))
            return true;
    }
    return false;
}

} // namespace vv

// Every pass's pipeline (Pipelines::compile): those of the context's lists
// and of its slots' lists.
int vv_context::compile_pipelines()
{
    list_passes();
    std::vector<Pass *> passes;
    auto add = [&](std::vector<Pass> &list) {
        for (Pass &pass : list)
            passes.push_back(&pass);
    };
    for (int slot = -1; slot < (int)slots.size(); ++slot) {  // those of every slot, then slot by slot
        for (const PassList &list : passLists)
            if (list.slot == slot)
                add(*list.passes);
        if (slot < 0)
            for (Conversion::ConvertSide &side : conversion.convertSides)  // (recorded on their own: Conversion::record)
                add(side.passes);
    }
    return pipelines.compile(passes);
}
