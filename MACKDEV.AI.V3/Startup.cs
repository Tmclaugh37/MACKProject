using Microsoft.EntityFrameworkCore;
using MACKDEV.Controllers;
using MessagePack;
using Microsoft.Extensions.Logging;
using static MACKDEV.ServerLoopLogic;
using Microsoft.Extensions.Options;
using MACKDEV.AI;
using MACKDEV.Infrastructure;
namespace MACKDEV
{
    public class Startup
    {
        public IConfiguration Configuration { get; }
        public Startup(IConfiguration configuration)
        {
            Configuration = configuration;
        }
        public void ConfigureServices(IServiceCollection services)
        {
       //     services.AddDbContextFactory<MACKAINeuronContext>(opts =>
    //opts.UseSqlServer(Configuration.GetConnectionString("MACKAINeuron")));


            // Keep your existing AI core + sprints:
            services.AddAiCore(Configuration); 
            //var modelDir = Path.Combine(AppContext.BaseDirectory, "models"); 
            services.Configure<IISServerOptions>(options =>
            {
                options.MaxRequestBodySize = null;//int.MaxValue;
            });
            //Enable Developer Mode: User Settings → Advanced → Developer Mode (toggle on).
             



            services.AddRazorPages(); 
            services.AddMvc().AddXmlSerializerFormatters();
            services.AddControllers();
            services.AddControllersWithViews(options =>{});
            services.AddDistributedMemoryCache();
            services.AddHttpContextAccessor();
            services.AddSignalR(o => {
                o.KeepAliveInterval = TimeSpan.FromSeconds(10);
                o.ClientTimeoutInterval = TimeSpan.FromSeconds(30); 
                o.EnableDetailedErrors = true;
                o.MaximumReceiveMessageSize = 8_388_608;
            }).AddMessagePackProtocol(options =>
            {
                options.SerializerOptions = MessagePackSerializerOptions.Standard
                    .WithResolver(MessagePack.Resolvers.ContractlessStandardResolver.Instance);
            });
            services.AddResponseCompression(); // Enable compression

           
            services.AddCors(options =>
            { 
                options.AddPolicy("CorsPolicy", builder =>
                {
                    builder.AllowAnyOrigin()// Add the IP address of the remote computer.
                           .AllowAnyHeader()
                           .AllowAnyMethod();
                });
            });  
        }
        public void Configure(IApplicationBuilder app, IWebHostEnvironment env)
        {

            //app.UseStaticFiles();
            if (env.IsDevelopment())
            {
                //app.UseBrowserLink();
                app.UseDeveloperExceptionPage();
            } else {
                app.UseExceptionHandler("/Home/Error");
                app.UseHsts();
            }
            app.UseHttpsRedirection();
            app.UseFileServer();
            app.UseCors("CorsPolicy");
            app.UseRouting();
            app.UseResponseCompression();

           
            app.UseEndpoints(endpoints =>
            {
                endpoints.MapControllerRoute(
                    name: "default",
                    pattern: "{controller=Home}/{action=Index}/{id?}");
                endpoints.MapRazorPages();
                endpoints.MapHub<ServerHub>("/Hub");
            });
        }
        public static void EncodecSelfTest(IAudioCodec codec, ILogger log)
        {
            int sr = 24000, T = sr * 2;  // 2.0 s
            var pcm = new float[T];
            double w = 2 * Math.PI * 440.0 / sr;
            for (int i = 0; i < T; i++) pcm[i] = (float)Math.Sin(w * i) * 0.2f;

            var tok = codec.Encode(pcm);
            int nq = tok.GetLength(0), tc = tok.GetLength(1);
            log.LogInformation("Encodec self-test: Nq={nq}, Tc={tc}", nq, tc);

            if (nq == 0 || tc == 0)
                log.LogError("Encodec self-test FAILED (empty tokens). Check encoder ONNX and I/O names.");

            var wav = codec.Decode(tok);
            log.LogInformation("Decode length (24k samples) = {len}", wav?.Length ?? 0);
        }

       
    }


}