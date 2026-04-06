def cache_init(model_kwargs, num_steps):   
    '''
    Initialization for cache.
    '''
    cache_dic = {}
    cache = {}
    cache_index = {}
    cache[-1]={}
    cache_index[-1]={}
    cache_index['layer_index']={}
    cache_dic['attn_map'] = {}
    cache_dic['attn_map'][-1] = {}
    for j in range(28):
        cache[-1][j] = {}
        cache_index[-1][j] = {}
        cache_dic['attn_map'][-1][j] = {}
    for i in range(num_steps):
        cache[i]={}
        for j in range(28):
            cache[i][j] = {}
    cache_dic['cache_type']           = model_kwargs['cache_type']
    cache_dic['cache_index']          = cache_index
    cache_dic['cache']                = cache
    cache_dic['fresh_ratio_schedule'] = model_kwargs['ratio_scheduler']
    cache_dic['fresh_ratio']          = model_kwargs['fresh_ratio']
    cache_dic['fresh_threshold']      = model_kwargs['fresh_threshold']
    cache_dic['force_fresh']          = model_kwargs['force_fresh']
    cache_dic['soft_fresh_weight']    = model_kwargs['soft_fresh_weight']
    cache_dic['flops']                = 0.0
    cache_dic['log_gpu_usage']        = bool(model_kwargs.get('log_gpu_usage', False))
    cache_dic['gpu_usage_log_path']   = model_kwargs.get('gpu_usage_log_path')
    cache_dic['gpu_usage_log']        = []
    cache_dic['log_block_utilization'] = bool(model_kwargs.get('log_block_utilization', False))
    cache_dic['block_util_log_path']   = model_kwargs.get('block_util_log_path')
    cache_dic['block_timing_log']      = []
    cache_dic['device_peak_flops']     = None
    cache_dic['test_FLOPs']            = model_kwargs['test_FLOPs'] or cache_dic['log_block_utilization']
    
    cache_dic['cache'][-1]['noise_steps'] = {}
    cache_dic['counter'] = 0.0
    
    current = {}
    current['num_steps'] = num_steps
    return cache_dic, current
    
